'''
Using teacher model to generate pseudo label
'''

from __future__ import print_function, division
import sys

import argparse
import time
import logging
import numpy as np
import torch
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import torchvision
# from core.raft_stereo import RAFTStereo
import core.stereo_datasets as datasets
import teacher_models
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
def validate_things(model,args, mixed_prec=False):
    """ Peform validation using the FlyingThings3D (TEST) split """
    model.eval()
    if args.val_datasets == "MS2":
        print(f"Generate pseudo labels on {args.val_datasets}")
        split_list = ['train', 'val', 'test_day', 'test_night', 'test_rain']
        val_dataset_list = [
            datasets.DataLoader_MS2(root=args.ms2_root, data_split=split, depth_path=True)
            for split in split_list
        ]

    elif args.val_datasets == "sceneflow":
        raise NotImplementedError("pseudo label generation for sceneflow is not supported in this release.")


    elapsed_list = []
    saved_count = 0
    for val_dataset in val_dataset_list:
        for val_id in tqdm(range(len(val_dataset))):
            image1, image2, flow_gt, valid_gt, depth_gt_path = val_dataset[val_id]
            output_pseudo_label_path = depth_gt_path.replace('depth_filtered','pseudo_label_selective_igev')
            image1 = image1[None].cuda()
            image2 = image2[None].cuda() # [1,1,H,W]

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
            ####save pseudo label
            flow_pr_save = flow_pr.numpy()
            os.makedirs(os.path.dirname(output_pseudo_label_path), exist_ok=True)
            np.save(output_pseudo_label_path.replace('.png','.npy'), flow_pr_save)
            saved_count += 1


            #####test pseudo label
            # pseudo_label_path = output_pseudo_label_path
            # pseudo_label_array = np.load(pseudo_label_path.replace('.png','.npy'))
            # flow = torch.from_numpy(pseudo_label_array)






    avg_runtime = float(np.mean(elapsed_list)) if len(elapsed_list) > 0 else 0.0
    if avg_runtime > 0:
        logging.info(f"Pseudo label generation finished: saved={saved_count}, avg_runtime={avg_runtime:.3f}s ({1.0/avg_runtime:.2f} FPS)")
    else:
        logging.info(f"Pseudo label generation finished: saved={saved_count}")

    # We do not compute accuracy metrics for pseudo label generation.
    return {'saved': saved_count, 'avg_runtime_s': avg_runtime}, {}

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
    parser.add_argument('--model_name', default='IGEVStereo', help="teacher model name (release default: IGEVStereo)")
    parser.add_argument('--save_train_writer', action='store_true', help='use mixed precision')
    parser.add_argument('--split', default='val', choices=['train','val','test','test_day','test_night','test_rain'],help="dataset split")
    # parser.add_argument('--modality', default='rgb',choices=['rgb', 'thr','nir','gray'], help="color augmentation")
    parser.add_argument('--val_datasets',  type=str,default='MS2', help="val datasets.")


    # Architecure choices
    parser.add_argument('--n_downsample', type=int, default=3, help="resolution of the disparity field (1/2^K)")


    args = parser.parse_args()

    model = getattr(teacher_models, args.model_name)()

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

    # Pseudo label generation only supports MS2 in this release.
    # (args.dataset is kept for historical compatibility.)
    results, _ = validate_things(model, args=args)

    if args.save_train_writer:
        from torch.utils.tensorboard import SummaryWriter
        from pathlib import Path

        cur_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        args.checkpoint_dir = args.checkpoint_dir + '/' + cur_time
        Path(args.checkpoint_dir).mkdir(exist_ok=True, parents=True)

        train_writer = SummaryWriter(args.checkpoint_dir)
        train_writer.add_scalar('pseudo_label/saved', results.get('saved', 0), 0)
        train_writer.add_scalar('pseudo_label/avg_runtime_s', results.get('avg_runtime_s', 0.0), 0)
        train_writer.close()
