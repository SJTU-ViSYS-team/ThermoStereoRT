from __future__ import print_function, division
import sys

import argparse
import time
import logging
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import torchvision
# from core.raft_stereo import RAFTStereo
import core.stereo_datasets as datasets
import models
# from core.utils.utils import InputPadder
from core.utils.utils import *
import torch.nn.functional as F
try:
    autocast = torch.cuda.amp.autocast
except:
    # dummy autocast for PyTorch < 1.6
    class autocast:
        def __init__(self, enabled):
            pass

        def __enter__(self):
            pass

        def __exit__(self, *args):
            pass

def RMSE(depth_est, depth_gt, valid):
    valid = (valid >= 0.5)

    rmse = torch.sqrt(F.mse_loss(depth_est[valid],depth_gt[valid],reduction="mean"))
    return rmse.item()


@torch.no_grad()
def validate_kitti_completion(model, args, mixed_prec=False):
    """ Peform validation using the FlyingThings3D (TEST) split """
    model.eval()

    val_dataset = datasets.KITTI_completion(image_set='val')

    mae_list, rmse_list = [], []

    img1, img2, gt_depth_list,sparse_depth_list, est_depth_list = [], [], [], [], []
    est_depth_stereo_list = []
    est_depth_decoder_list = []
    est_depth_decoder_conf_list = []
    # pseudo_label_list = []

    for val_id in tqdm(range(len(val_dataset))):
        image1, image2, gt_depth, gt_valid,  sparse_depth, sparse_valid = val_dataset[val_id]
        image1 = image1[None].cuda()
        image2 = image2[None].cuda()
        sparse_depth = sparse_depth[None].cuda()

        padder = InputPadder(image1.shape, divis_by=32)
        image1, image2, sparse_depth = padder.pad(image1, image2, sparse_depth)

        with autocast(enabled=mixed_prec):
            # est_depth= model(image1, image2, sparse_depth, test_mode=True)
            est_bundle = model(image1, image2, sparse_depth, test_mode=True)
            est_depth = est_bundle["est_depth"]


        est_depth = padder.unpad(est_depth).cpu().squeeze(0)
        image1 = padder.unpad(image1).cpu()
        image2 = padder.unpad(image2).cpu()
        sparse_depth = padder.unpad(sparse_depth).cpu().squeeze(0)

        assert est_depth.shape == gt_depth.shape
        mae = torch.abs(est_depth - gt_depth)[gt_valid].mean().item()
        rmse = RMSE(est_depth, gt_depth, (gt_depth > 0) & (gt_depth < 80))

        mae_list.append(mae)
        rmse_list.append(rmse)

        if val_id % 50 == 0:
            img1.append(image1)
            img2.append(image2)
            gt_depth_list.append(gt_depth)
            est_depth_list.append(est_depth)
            sparse_depth_list.append(sparse_depth)
            est_depth_stereo_list.append(est_bundle["est_depth_1"].cpu().squeeze(0))
            est_depth_decoder_list.append(est_bundle["est_depth_2"].cpu().squeeze(0))
            est_depth_decoder_conf_list.append(est_bundle["confidence_map"].cpu().squeeze(0))
            # pseudo_label_list.append(est_bundle["pseudo_label"].cpu().squeeze(0))


    mae_list = np.array(mae_list)
    rmse_list = np.array(rmse_list)

    mae = np.mean(mae_list)
    rmse = np.mean(rmse_list)

    print("Validation KITTI Completion: %f, %f" % (mae,rmse))
    return {'mae': mae, 'rmse':rmse}, {'img1': img1, 'img2': img2, 'gt_depth': gt_depth_list,'sparse_depth':sparse_depth_list, 'est_depth':est_depth_list,
                                       'est_depth_stereo':est_depth_stereo_list, 'est_depth_decoder':est_depth_decoder_list,
                                       'est_depth_decoder_conf':est_depth_decoder_conf_list
                                       }

@torch.no_grad()
def validate_things(model,args, mixed_prec=False):
    """ Peform validation using the FlyingThings3D (TEST) split """
    model.eval()
    try:
        split = args.split
    except AttributeError as e:
        split = 'val'
        pass
    if args.val_datasets == "MS2":
        print(f"test on {args.val_datasets}")
        val_dataset = datasets.DataLoader_MS2(root=args.ms2_root, data_split=split, val_400=True)
    elif args.val_datasets == "sceneflow":
        print(f"test on {args.val_datasets}")
        val_dataset = datasets.SceneFlowDatasets(dstype='frames_finalpass', things_test=True)


    out_list, epe_list, elapsed_list = [], [], []
    d_metric = {'d0_5': 0.5, 'd1': 1.0, 'd2': 2.0, 'd3': 3.0, 'd4': 4.0, 'd5': 5.0}
    out_dict = {'d0_5': 0, 'd1': 0, 'd2': 0, 'd3': 0, 'd4': 0, 'd5': 0}

    out_sum = {'d0_5': 0.0, 'd1': 0.0, 'd2': 0.0, 'd3': 0.0, 'd4': 0.0, 'd5': 0.0}
    val_num_sum = 0.0
    flow_pr_list = []
    img1, img2, gt_flow = [], [], []
    for val_id in tqdm(range(len(val_dataset))):
        image1, image2, flow_gt, valid_gt = val_dataset[val_id]
        image1 = image1[None].cuda()
        image2 = image2[None].cuda()

        # padder = InputPadder(image1.shape, divis_by=32)
        padder = InputPadder(image1.shape, divis_by=64)
        image1, image2= padder.pad(image1, image2)
        try:
            model.init_bhw(1, image1.shape[-2], image1.shape[-1])
        except:
            pass
        with autocast(enabled=mixed_prec):
            start = time.time()
            est_bundle = model(image1, image2, test_mode=True)
            end = time.time()
        if val_id > 30:
            elapsed_list.append(end - start)
        flow_pr = est_bundle["disp_preds"][-1]
        flow_pr = padder.unpad(flow_pr).cpu().squeeze(0)
        assert flow_pr.shape == flow_gt.shape, (flow_pr.shape, flow_gt.shape)
        epe = torch.sum((flow_pr - flow_gt)**2, dim=0).sqrt()

        epe = epe.flatten()
        val = (valid_gt.flatten() >= 0.5) & (flow_gt.abs().flatten() < 192)
        val_num_sum += val.sum()
        out = (epe > 1.0)
        if torch.any(torch.isnan(epe[val].mean())):
            continue
        epe_list.append(epe[val].mean().item())
        out_list.append(out[val].cpu().numpy())
        for i in d_metric.keys():
            out = (epe > float(d_metric[i]))
            out_sum[i] += out[val].sum()


        if val_id % 50 == 0:
            flow_pr_list.append(flow_pr)
            img1.append(image1)
            img2.append(image2)
            gt_flow.append(flow_gt)

    epe_list = np.array(epe_list)
    out_list = np.concatenate(out_list)

    epe = np.mean(epe_list)
    # d1 = 100 * np.mean(out_list)
    for i in d_metric.keys():
        out_dict[i] = 100 * out_sum[i] / (val_num_sum + 1e-6)

    if len(elapsed_list) > 0:
        avg_runtime = np.mean(elapsed_list)
    else:
        avg_runtime = 0.0001

    d0_5 = out_dict['d0_5'].item()
    d1 = out_dict['d1'].item()
    d2 = out_dict['d2'].item()
    d3 = out_dict['d3'].item()
    d4 = out_dict['d4'].item()
    d5 = out_dict['d5'].item()

    # print("Validation FlyingThings: %f, %f" % (epe, d1))
    # return {'things-epe': epe, 'things-d1': d1}, {'flow_pre': flow_pr_list, 'img1': img1, 'img2': img2, 'gt': gt_flow}

    logging.info(
        f"validation for train_data={args.val_datasets}: EPE {round(epe, 4)}, d0.5 {round(d0_5, 4)}, d1 {round(d1, 4)},d2 {round(d2, 4)},d3 {round(d3, 4)},d4 {round(d4, 4)},d5 {round(d5, 4)},{format(1 / avg_runtime, '.2f')}-FPS {format(avg_runtime, '.3f')}s")
    del epe_list, out_list, elapsed_list
    torch.cuda.empty_cache()
    return {'epe': epe, 'd0_5': d0_5, 'd1': d1, 'd2': d2, 'd3': d3, 'd4': d4, 'd5': d5}, {'flow_pre': flow_pr_list,
                                                                                          'img1': img1, 'img2': img2,
                                                                                          'gt': gt_flow}

def vis_bundle(est_bundle):
    unloader = torchvision.transforms.ToPILImage()
    for k,v in est_bundle.items():
        v = v.cpu().squeeze(0)
        v = unloader(v)
        plt.figure()
        plt.imshow(v, cmap='gray', vmin=0, vmax=1)
        plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='naive', help="name your experiment")
    parser.add_argument('--distributed', default=True, help="distributed learning")
    parser.add_argument('--restore_ckpt', type=str, default=None, help="restore checkpoint")
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--checkpoint_dir', default='checkpoints', help="name your experiment")
    parser.add_argument('--dataset_root', default='dataset', help="dataset root")
    parser.add_argument('--dataset',type = str, default='sceneflow', help="dataset root")
    parser.add_argument('--ms2_root', type=str, default='datasets/MS2dataset', help='KAIST MS2 dataset root folder')
    parser.add_argument('--train_datasets', nargs='+', default=['sceneflow'], help="training datasets.")
    parser.add_argument('--model_name', default='ThermoStereo', help="model name (release default: ThermoStereo)")
    parser.add_argument('--save_train_writer', action='store_true', help='use mixed precision')
    parser.add_argument('--split', default='val', choices=['train','val','test','test_day','test_night','test_rain'],help="dataset split")
    # parser.add_argument('--modality', default='rgb',choices=['rgb', 'thr','nir','gray'], help="color augmentation")
    parser.add_argument('--val_datasets',  type=str,default='MS2', help="val datasets.")


    # Architecure choices
    parser.add_argument('--n_downsample', type=int, default=3, help="resolution of the disparity field (1/2^K)")


    args = parser.parse_args()

    model = getattr(models, args.model_name)()

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s')

    if args.restore_ckpt is not None:
        assert args.restore_ckpt.endswith(".pth")
        logging.info("Loading checkpoint...")
        checkpoint = torch.load(args.restore_ckpt)
        model.load_state_dict(checkpoint, strict=True)
        # model.load_state_dict(checkpoint['model'], strict=True)
        logging.info(f"Done loading checkpoint")

    model.cuda()
    model.eval()

    print(f"The model has {format(count_parameters(model) / 1e6, '.2f')}M learnable parameters.")

    # The CUDA implementations of the correlation volume prevent half-precision
    # rounding errors in the correlation lookup. This allows us to use mixed precision
    # in the entire forward pass, not just in the GRUs & feature extractors.
    # use_mixed_precision = args.corr_implementation.endswith("_cuda")

    if args.dataset == 'kitti_completion':
        results, results_vis =  validate_kitti_completion(model, args=args)
    elif args.dataset == 'sceneflow':
        # results, results_vis = validate_things(model.module, args=args)
        results, results_vis = validate_things(model, args=args)
    if args.save_train_writer:
        from torch.utils.tensorboard import SummaryWriter
        from pathlib import Path
        cur_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        args.checkpoint_dir = args.checkpoint_dir + '/' + cur_time
        Path(args.checkpoint_dir).mkdir(exist_ok=True, parents=True)
        train_writer = SummaryWriter(args.checkpoint_dir)
        total_steps = 0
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
