import argparse
import logging
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys

from torch.utils.tensorboard import SummaryWriter
import torch
import torch.nn as nn
import torch.optim as optim

import models

from core.utils.utils import *
import json
import os
from ptflops import get_model_complexity_info
from evaluate_binocular import *
import core.stereo_datasets as datasets
import torch.distributed as dist

try:
    from torch.cuda.amp import GradScaler
except:
    # dummy GradScaler for PyTorch < 1.6
    class GradScaler:
        def __init__(self):
            pass

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer):
            pass

        def step(self, optimizer):
            optimizer.step()

        def update(self):
            pass

def fetch_optimizer(args, model):
    """ Create the optimizer and learning rate scheduler """
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wdecay, eps=1e-8)
    if args.restore_ckpt is not None and args.resume:
        assert args.restore_ckpt.endswith(".pth")
        last_epoch = int(os.path.split(args.restore_ckpt)[1].split('_')[0])
    else:
        last_epoch = -1


    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, args.lr, args.num_steps + 100,
                                              pct_start=0.01, cycle_momentum=False, anneal_strategy='linear')
    scheduler.last_epoch = last_epoch
    # scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[5, 10, 15])

    return optimizer, scheduler

    # return optimizer
def flow_loss(flow_pred, flow_gt, valid, loss_gamma=0.9, max_flow=700):
    """ Loss function defined over flow prediction """


    flow_loss = 0.0

    # exlude invalid pixels and extremely large diplacements
    mag = torch.sum(flow_gt**2, dim=1).sqrt()

    # exclude extremly large displacements
    valid = ((valid >= 0.5) & (mag < max_flow)).unsqueeze(1)
    assert valid.shape == flow_gt.shape, [valid.shape, flow_gt.shape]
    assert not torch.isinf(flow_gt[valid.bool()]).any()



    assert not torch.isnan(flow_pred).any() and not torch.isinf(flow_pred).any()
    # We adjust the loss_gamma so it is consistent for any number of RAFT-Stereo iterations
    loss = (flow_pred- flow_gt).abs()
    assert loss.shape == valid.shape, [loss.shape, valid.shape, flow_gt.shape, flow_pred.shape]
    flow_loss += loss[valid.bool()].mean()

    epe = torch.sum((flow_pred - flow_gt)**2, dim=1).sqrt()
    epe = epe.view(-1)[valid.view(-1)]

    metrics = {
        'epe': epe.mean().item(),
        '1px': (epe < 1).float().mean().item(),
        '3px': (epe < 3).float().mean().item(),
        '5px': (epe < 5).float().mean().item(),
    }

    return flow_loss, metrics
def sequence_loss(flow_preds, flow_gt, valid, loss_gamma=0.9, max_flow=700):
    """ Loss function defined over sequence of flow predictions """

    n_predictions = len(flow_preds)
    assert n_predictions >= 1
    flow_loss = 0.0

    # exlude invalid pixels and extremely large diplacements
    mag = torch.sum(flow_gt**2, dim=1).sqrt()

    # exclude extremly large displacements
    valid = ((valid >= 0.5) & (mag < max_flow)).unsqueeze(1)
    assert valid.shape == flow_gt.shape, [valid.shape, flow_gt.shape]
    assert not torch.isinf(flow_gt[valid.bool()]).any()

    for i in range(n_predictions):
        assert not torch.isnan(flow_preds[i]).any() and not torch.isinf(flow_preds[i]).any()
        # We adjust the loss_gamma so it is consistent for any number of RAFT-Stereo iterations
        try:
            adjusted_loss_gamma = loss_gamma**(15/(n_predictions - 1))
        except:
            adjusted_loss_gamma = 1
        i_weight = adjusted_loss_gamma**(n_predictions - i - 1)
        i_loss = (flow_preds[i] - flow_gt).abs()
        assert i_loss.shape == valid.shape, [i_loss.shape, valid.shape, flow_gt.shape, flow_preds[i].shape]
        flow_loss += i_weight * i_loss[valid.bool()].mean()

    epe = torch.sum((flow_preds[-1] - flow_gt)**2, dim=1).sqrt()
    epe = epe.view(-1)[valid.view(-1)]

    metrics = {
        'epe': epe.mean().item(),
        '1px': (epe < 1).float().mean().item(),
        '3px': (epe < 3).float().mean().item(),
        '5px': (epe < 5).float().mean().item(),
    }

    return flow_loss, metrics
class Logger:
    SUM_FREQ = 100

    def __init__(self, model, scheduler):
        self.model = model
        self.scheduler = scheduler
        self.total_steps = 0
        self.running_loss = {}
        self.writer = SummaryWriter(log_dir='runs')  # 目录不存在将创建。相对路径，工程root目录下


    def _print_training_status(self):
        metrics_data = [self.running_loss[k] / Logger.SUM_FREQ for k in sorted(self.running_loss.keys())]
        training_str = "[{:6d}, {:10.7f}] ".format(self.total_steps + 1, self.scheduler.get_last_lr()[0])
        # training_str = "[{:6d},] ".format(self.total_steps + 1)

        metrics_str = ("{:10.4f}, " * len(metrics_data)).format(*metrics_data)

        # print the training status
        logging.info(f"Training Metrics ({self.total_steps}): {training_str + metrics_str}")

        if self.writer is None:
            self.writer = SummaryWriter(log_dir='runs')

        for k in self.running_loss:
            self.writer.add_scalar(k, self.running_loss[k] / Logger.SUM_FREQ, self.total_steps)
            self.running_loss[k] = 0.0

    def push(self, metrics):
        self.total_steps += 1

        for key in metrics:
            if key not in self.running_loss:
                self.running_loss[key] = 0.0

            self.running_loss[key] += metrics[key]

        if self.total_steps % Logger.SUM_FREQ == Logger.SUM_FREQ - 1:
            self._print_training_status()
            self.running_loss = {}

    def write_dict(self, results):
        if self.writer is None:
            self.writer = SummaryWriter(log_dir='runs')

        for key in results:
            self.writer.add_scalar(key, results[key], self.total_steps)

    def close(self):
        self.writer.close()

def save_args(args, filename='args.json'):
    args_dict = vars(args)
    save_path = os.path.join(args.checkpoint_dir, filename)

    # Save all training args when resuming training
    with open(save_path, 'a') as f:
        json.dump(args_dict, f, indent=4, sort_keys=False)
        f.write('\n\n')

def save_command(save_path, filename='command_train.txt'):
    command = sys.argv
    save_file = os.path.join(save_path, filename)
    # Save all training commands when resuming training
    with open(save_file, 'a') as f:
        f.write(' '.join(command))
        f.write('\n\n')

def ptflops_input_constructor(input_shape, device='cuda'):
    b, c, h, w = input_shape
    inputs = {'img0': torch.randn(b, c, h, w).to(device), 'img1': torch.randn(b, c, h, w).to(device)}
    return inputs




def train(args):



    # model = nn.DataParallel(RAFTStereo(args))
    model = getattr(models, args.model_name)()
    model.cuda()
    init_bhw_flag = True
    if dist.get_rank()==0:
        try:
            model.init_bhw(1, args.image_size[0], args.image_size[1])
        except:
            print("no need for init_bhw")
            init_bhw_flag = False
        num_params = count_parameters(model)
        print("Parameter Count: %d" % num_params)  # 11116176
        num_params_named = count_parameters_named(model)
        macs, params = get_model_complexity_info(model, (1, 1, args.image_size[0], args.image_size[1]), as_strings=True,
                                                 input_constructor=ptflops_input_constructor,
                                                 print_per_layer_stat=True, verbose=True)
        print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
        print('{:<30}  {:<8}'.format('Number of parameters: ', params))


        logging.basicConfig(level=logging.INFO,
                            format='%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s')

        cur_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        args.checkpoint_dir = args.checkpoint_dir + '/' + cur_time

        #####
        for dataset in args.train_datasets:
            args.checkpoint_dir = args.checkpoint_dir + '_' + dataset


        #####ft
        if args.restore_ckpt is not None:
            assert args.restore_ckpt.endswith(".pth")
            ckpt_parent_folder = args.restore_ckpt.split("/")[-2]
            args.checkpoint_dir = args.checkpoint_dir + '_' + ckpt_parent_folder

        Path(args.checkpoint_dir).mkdir(exist_ok=True, parents=True)
        train_writer = SummaryWriter(args.checkpoint_dir)
        save_args(args)
        save_command(args.checkpoint_dir)

        save_name = '%d_parameters' % num_params
        flops_dict = {'Num_all': num_params, 'img_size': args.image_size, 'Macs': macs}
        num_params_dict = {**flops_dict, **num_params_named}
        save_params_num(os.path.join(args.checkpoint_dir, save_name), num_params_dict)
    if init_bhw_flag:
        model.init_bhw(args.batch_size, args.image_size[0], args.image_size[1])

    train_loader, train_sampler = datasets.fetch_dataloader(args)
    optimizer, scheduler = fetch_optimizer(args, model)
    # optimizer = fetch_optimizer(args, model)
    total_steps = 0
    logger = Logger(model, scheduler)
    # logger = Logger(model)

    model_without_ddp = model
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank], broadcast_buffers=False,
                                                      find_unused_parameters=True)
    if args.restore_ckpt is not None:
        assert args.restore_ckpt.endswith(".pth")
        if args.resume:
            start_steps = int(os.path.split(args.restore_ckpt)[1].split('_')[0])
            total_steps += start_steps
        logging.info("Loading checkpoint...")
        checkpoint = torch.load(args.restore_ckpt)
        try:
            model_without_ddp.load_state_dict(checkpoint, strict=True)
        except:
            print("Loading module...")
            from  collections import OrderedDict
            checkpoint_new = OrderedDict()
            for key, value in checkpoint.items():
                checkpoint_new[key.split("module.")[1]] = value
            model_without_ddp.load_state_dict(checkpoint_new, strict=True)
        logging.info(f"Done loading checkpoint")

    model.train()
    # model.eval()
    # model.module.freeze_bn()  # We keep BatchNorm frozen

    # validation_frequency = 5000
    # recordVisual_fre = 100
    validation_frequency = args.validation_frequency
    recordVisual_fre = args.recordVisual_fre

    scaler = GradScaler(enabled=args.mixed_precision)

    should_keep_training = True
    global_batch_num = 0
    global_epoch = 0
    while should_keep_training:
        if args.distributed:
            train_loader.sampler.set_epoch(global_epoch)

        for i_batch,  data_blob in enumerate(tqdm(train_loader)):
            optimizer.zero_grad()
            lr = optimizer.state_dict()['param_groups'][0]['lr']
            train_writer.add_scalar('train/lr', lr, total_steps)
            image1, image2, flow, valid = [x.cuda() for x in data_blob]
            if init_bhw_flag:
                model.module.init_bhw(args.batch_size, args.image_size[0], args.image_size[1])

            # assert model.training
            # image1 = (2 * (image1 / 255.0) - 1.0).contiguous()
            # image2 = (2 * (image2 / 255.0) - 1.0).contiguous()
            # # print(f"image1shape:{image1.shape}")#[1,3,320,720]


            # est_depth = model(image1, image2, sparse_depth)
            est_bundle = model(image1, image2)
            assert model.training
            disp_preds = est_bundle["disp_preds"]
            disp = est_bundle["disp_preds"][-1]

            mask_disp = (valid >= 0.5)


            # loss, metrics = flow_loss(disp, flow,valid)
            loss, metrics = sequence_loss(disp_preds, flow,valid)

            # print(f'i_batch-{i_batch}: loss({loss}), metrics ({metrics})')
            logger.writer.add_scalar("live_loss", loss.item(), global_batch_num)
            logger.writer.add_scalar(f'learning_rate', optimizer.param_groups[0]['lr'], global_batch_num)
            global_batch_num += 1
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            scaler.step(optimizer)
            scheduler.step()
            scaler.update()

            logger.push(metrics)

            if dist.get_rank() == 0 and total_steps % recordVisual_fre == 0:
                img_summary = dict()
                img_summary['left'] = image1
                img_summary['right'] = image2
                img_summary['gt_disp'] = flow.squeeze(1)

                img_summary['disp_pred'] = disp.squeeze(1)

                img_summary[f'disp_error'] = depth_error_img(disp.squeeze(1), flow.squeeze(1))

                save_images(train_writer, 'train', img_summary, total_steps)

                train_writer.add_scalar('train/epe', metrics['epe'], total_steps)
                train_writer.add_scalar('train/1px', metrics['1px'], total_steps)
                train_writer.add_scalar('train/3px', metrics['3px'], total_steps)
                train_writer.add_scalar('train/5px', metrics['5px'], total_steps)


            if dist.get_rank() == 0 and total_steps % validation_frequency == validation_frequency - 1:
                save_path = Path(args.checkpoint_dir + '/%d_%s.pth' % (total_steps + 1, args.name))
                logging.info(f"Saving file {save_path.absolute()}")
                torch.save(model_without_ddp.state_dict(), save_path)

                results, results_vis = validate_things(model.module, args=args)
                for img_n in range(len(results_vis['img1'])):
                    img_summary = dict()
                    img_summary['left'] = results_vis['img1'][img_n]
                    img_summary['right'] = results_vis['img2'][img_n]
                    img_summary['gt_disp'] = results_vis['gt'][img_n]
                    img_summary['disp_pred'] = results_vis['flow_pre'][img_n]

                    # img_summary['pseudo_label'] = results_vis['pseudo_label'][img_n]
                    img_summary[f'disp_error'] = depth_error_img(results_vis['flow_pre'][img_n],
                                                                    results_vis['gt'][img_n])

                    save_images(train_writer, 'val_img' + str(img_n), img_summary, total_steps)
                # train_writer.add_scalar('val/rmse', results['rmse'], total_steps)
                train_writer.add_scalar('val/epe', results['epe'], total_steps)

                logger.write_dict(results)

                model.train()


            total_steps += 1

            if total_steps > args.num_steps:
                should_keep_training = False
                break

        if len(train_loader) >= 10000:
            save_path = Path(args.checkpoint_dir + '/%d_epoch_%s.pth.gz' % (total_steps + 1, args.name))
            logging.info(f"Saving file {save_path}")
            torch.save(model_without_ddp.state_dict(), save_path)
        global_epoch+=1

    print("FINISHED TRAINING")
    logger.close()
    PATH = args.checkpoint_dir + '/%s.pth' % args.name
    torch.save(model_without_ddp.state_dict(), PATH)

    return PATH

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='naive', help="name your experiment")
    parser.add_argument('--distributed',  default=True, help="distributed learning")
    parser.add_argument('--restore_ckpt', type=str, default=None,help="restore checkpoint")
    parser.add_argument('--resume', action='store_true', help='resume step')
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--checkpoint_dir', default='checkpoints', help="name your experiment")
    parser.add_argument('--dataset_root', default='dataset', help="dataset root")
    parser.add_argument('--ms2_root', type=str, default='datasets/MS2dataset', help='KAIST MS2 dataset root folder')
    parser.add_argument('--model_name', default='ThermoStereo', help="model name (release default: ThermoStereo)")
    # parser.add_argument('--modality', default='rgb',choices=['rgb', 'thr','nir','gray'], help="color augmentation")

    # Training parameters
    parser.add_argument('--batch_size', type=int, default=8, help="batch size used during training.")
    # parser.add_argument('--train_datasets', nargs='+', default=['sceneflow'], help="training datasets.")
    parser.add_argument('--train_datasets', nargs='+',default=['MS2'], help="training datasets.")
    parser.add_argument('--val_datasets',  type=str,default='MS2', help="val datasets.")
    parser.add_argument('--pseudo_label', action='store_true', help='using pseudo_label')

    parser.add_argument('--lr', type=float, default=0.0002, help="max learning rate.")
    parser.add_argument('--num_steps', type=int, default=100000, help="length of training schedule.")
    parser.add_argument('--image_size', type=int, nargs='+', default=[320, 720],
                        help="size of the random image crops used during training.")
    parser.add_argument('--num_workers', type=int, default=8,
                        help="number of workers.")
    parser.add_argument('--wdecay', type=float, default=.00001, help="Weight decay in optimizer.")

    # Validation parameters

    parser.add_argument('--validation_frequency', type=int, default=5000,
                        help="frequency of validation")
    parser.add_argument('--recordVisual_fre', type=int, default=100,
                        help="frequency of record.")
    # Architecure choices
    parser.add_argument('--n_downsample', type=int, default=3, help="resolution of the disparity field (1/2^K)")


    # Data augmentation
    parser.add_argument('--occlusion_aug_prob', action='store_true', help='simulate occlusion')
    parser.add_argument('--img_gamma', type=float, nargs='+', default=None, help="gamma range")
    parser.add_argument('--saturation_range', type=float, nargs='+', default=None, help='color saturation')
    parser.add_argument('--do_flip', default=False, choices=['h', 'v'],
                        help='flip the images horizontally or vertically')
    parser.add_argument('--spatial_scale', type=float, nargs='+', default=[0, 0], help='re-scale the images randomly')
    parser.add_argument('--noyjitter', action='store_true', help='don\'t simulate imperfect rectification')
    parser.add_argument("--local_rank", type = int, default=0, help = 'local rank for DistributedDataParallel' )
    args = parser.parse_args()

    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ['WORLD_SIZE'])
        print(f"RANK and WORLD_SIZE in environ: {rank}/{world_size}")
    else:
        rank = -1
        world_size = -1
    torch.cuda.set_device(args.local_rank)
    torch.distributed.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank)
    torch.distributed.barrier()

    seed = 1234 + dist.get_rank()
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True

    # logging.basicConfig(level=logging.INFO,
    #                     format='%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s')
    #
    # cur_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    # args.checkpoint_dir = args.checkpoint_dir + '/' + cur_time
    # Path(args.checkpoint_dir).mkdir(exist_ok=True, parents=True)

    train(args)
