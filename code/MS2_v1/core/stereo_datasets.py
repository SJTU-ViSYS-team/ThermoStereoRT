# Data loading based on https://github.com/NVIDIA/flownet2-pytorch

import numpy as np
import torch
import torch.utils.data as data
import torch.nn.functional as F
import logging
import os
import re
import copy
import cv2
import math
from PIL import Image
import random
# from pathlib import Path #######?why pathlib
from glob import glob
import os.path as osp

from core.utils import frame_utils
from core.utils.augmentor import FlowAugmentor, SparseFlowAugmentor
from path import Path
from core.utils.utils import load_as_float_img, load_as_float_depth,visualize_disp_as_numpy, visualize_depth_as_numpy, Raw2Celsius


def replace_last(string, old, new):
    index = string.rfind(old)
    if index == -1:
        return string
    else:
        return string[:index] + new + string[index + len(old):]


class DataLoader_MS2(data.Dataset):
    """A data loader where the files are arranged in this way:
        * Structure of "KAIST MS2 dataset"
        |--sync_data
            |-- <Seq name>
                |-- rgb, nir, thr
                    |-- img_left
                    |-- img_right
                |-- lidar
                    |-- left
                    |-- right
                |-- gps_imu
                    |-- data
                |-- calib.npy
        |--proj_depth
            |-- <Seq name>
                |-- rgb, nir, thr
                    |-- depth
                    |-- intensity
                    |-- depth_multi
                    |-- intensity_multi
                    |-- depth_filtered
        |--odom
            |-- <Seq name>
                |-- rgb, nir, thr, odom
        |-- train_list.txt
        |-- val_list.txt
        |-- test_list.txt
    """
    def __init__(self,aug_params=None, root='datasets/MS2dataset', seed=None, data_split='train', modality='thr', \
                 data_format='StereoMatch', sampling_step=1, set_length=1, set_interval=1, opt=None, pseudo_label=False,depth_path=False,val_400=False):
        super(DataLoader_MS2, self).__init__()
        self.depth_path = depth_path
        self.pseudo_label = pseudo_label
        self.val_400 = val_400

        np.random.seed(seed)
        random.seed(seed)

        # read (train/val/test) data list
        self.root = Path(root)
        if data_split == 'train':
            data_list_file = self.root/'train_list.txt'
        elif data_split == 'val':
            data_list_file = self.root/'val_list.txt'
        elif data_split == 'test':
            data_list_file = self.root/'test_list.txt'
        elif data_split == 'test_day':
            data_list_file = self.root/'test_day_list.txt'
        elif data_split == 'test_night':
            data_list_file = self.root/'test_night_list.txt'
        elif data_split == 'test_rain':
            data_list_file = self.root/'test_rainy_list.txt'
        else: # when data_split is a specific sequence name
            data_list_file = data_split

        # check if data_list_file has the .txt extension and create a list of folders
        if 'txt' in data_list_file:
            self.seq_list = [seq_name[:-1] for seq_name in open(data_list_file)]
        else:
            self.seq_list = [data_list_file]
        self.data_split = data_split
        self.modality = modality
        self.data_format = data_format
        self.extrinsics = self.set_extrinsics()

        # determine which data getter function to use
        if data_format == 'MonoDepth': # Monocular depth estimation, dict: {'img', 'depth'}
            self.data_getter = self.get_data_MonoDepth
            self.crawl_folders_depth(sampling_step, set_length, set_interval)
        elif data_format == 'StereoMatch':
            self.data_getter = self.get_data_StereoMatching
            self.crawl_folders_depth(sampling_step, set_length, set_interval)
        elif data_format == 'MultiViewImg':
            self.data_getter = self.get_data_MultiViewImg
            self.crawl_folders_depth(sampling_step, set_length, set_interval)
        elif data_format == 'Odometry':
            self.data_getter = self.get_data_Odometry
            self.crawl_folders_pose(sampling_step, set_length, set_interval)
        else:
            raise NotImplementedError(f"not supported type {data_format} in KAIST MS2 dataset.")

    def __getitem__(self, index):
        if isinstance(self.modality, list):
            results = {}
            if "rgb" in self.modality: results["rgb"] = self.data_getter(index, 'rgb')
            if "nir" in self.modality: results["nir"] = self.data_getter(index, 'nir')
            if "thr" in self.modality: results["thr"] = self.data_getter(index, 'thr')
            results["extrinsics"] = self.get_extrinsic()
            return results
        else:
            results = self.data_getter(index, self.modality)
            if self.modality == 'thr' and self.data_format=='StereoMatch':
                img1 = torch.from_numpy(Raw2Celsius(results["tgt_left"])).permute(2, 0, 1).float()
                img2 = torch.from_numpy(Raw2Celsius(results["tgt_right"])).permute(2, 0, 1).float()

                depth_gt_path = results["depth_gt_path"]
                if self.pseudo_label:
                    pseudo_label_path = depth_gt_path.replace('depth_filtered','pseudo_label_selective_igev')
                    pseudo_label_array = np.load(pseudo_label_path.replace('.png','.npy'))
                    flow = torch.from_numpy(pseudo_label_array)

                else:
                    flow = results["tgt_disp_gt"].unsqueeze(0)
                valid=(flow[0].abs() < 512)& (flow[0].abs() >  0. )
            if self.depth_path:
                return img1, img2, flow, valid.float(), depth_gt_path
            else:
                return img1, img2, flow, valid.float()

    def __len__(self):
        if isinstance(self.modality, list):
            return len(self.samples['rgb'])
        else:
            if self.val_400 and self.data_split=='val':
                return 400
            return len(self.samples[self.modality])

    def set_extrinsics(self) :
        # extrinsics matries are all same across the sequences, thus use the same values
        calib_path = osp.join(self.root, "sync_data", self.seq_list[0], "calib.npy")
        calib = np.load(calib_path, allow_pickle=True).item()

        ext_NIR2THR = np.concatenate([calib['R_nir2thr'], calib['T_nir2thr']*0.001], axis=1) # mm -> m scale conversion.
        ext_NIR2RGB = np.concatenate([calib['R_nir2rgb'], calib['T_nir2rgb']*0.001], axis=1)

        ext_THR2NIR = np.linalg.inv(np.concatenate([ext_NIR2THR, [[0,0,0,1]]],axis=0))
        ext_THR2RGB = np.matmul(np.concatenate([ext_NIR2RGB, [[0,0,0, 1]]],axis=0), ext_THR2NIR)

        ext_RGB2NIR = np.linalg.inv(np.concatenate([ext_NIR2RGB, [[0,0,0,1]]],axis=0))
        ext_RGB2THR = np.linalg.inv(ext_THR2RGB)

        extrinsics = {}
        extrinsics["NIR2THR"] = torch.as_tensor(ext_NIR2THR)
        extrinsics["NIR2RGB"] = torch.as_tensor(ext_NIR2RGB)

        extrinsics["THR2NIR"] = torch.as_tensor(ext_THR2NIR[0:3,:])
        extrinsics["THR2RGB"] = torch.as_tensor(ext_THR2RGB[0:3,:])

        extrinsics["RGB2NIR"] = torch.as_tensor(ext_RGB2NIR[0:3,:])
        extrinsics["RGB2THR"] = torch.as_tensor(ext_RGB2THR[0:3,:])
        return extrinsics

    def crawl_folders_depth(self, sampling_step, set_length, set_interval):
        # Args:
        # - sampling_step: sampling data from the crawled sample sets every N step.
        # - set_length: control length of each sample set
        #               if length = 1, each sample set only has time T sample, (i.e., single-view)
        #               if length > 1, each sample set has {T-N, ..., T, ..., T+N} (i.e., multi-view)
        # - set_interval: control interval between samples within sample set
        #               if set_interval = N, each sample set has {T-N*M, ..., T-N, T, T+N, .., T+N*M}
        # if you want to do monocular vision task, set set_length = 1, set_interval = 1
        # if you want to do multi-view vision task, set set_length > 1 (odd number), set_interval >= 1
        # e.g., sampling_step = 2, set_length = 3, set_interval = 1
        # final sample sets = {{T-1, T, T+1}, {(T+2)-1, (T+2), (T+2)+1}, ...}

        # define shifts to select reference frames
        demi_length = (set_length-1)//2
        shifts = [set_interval*i for i in range(-demi_length, demi_length + 1)]
        for i in range(1, 2*demi_length):
            shifts.pop(1)

        # crawl the request modality list
        sensor_list = []
        if isinstance(self.modality, list):
            for modal in self.modality:
                sensor_list.append(modal)
        else:
            sensor_list.append(self.modality)

        # iterate over sensor modalities
        sample_sets = {}
        for sensor in sensor_list:
            # create an empty list to store sample set for current sensor modality
            sample_set = []
            for seq in self.seq_list: # iterate over each sequence
                calib_path = osp.join(self.root, "sync_data", seq, "calib.npy")
                calib = np.load(calib_path, allow_pickle=True).item()

                # read intrinsics and extrinsics (L/R) for current sensor modality
                if sensor == "rgb":
                    intrinsics     = calib['K_rgbL'].astype(np.float32)
                    extrinsics_L2R = np.concatenate([calib['R_rgbR'],calib['T_rgbR']*0.001], axis=1).astype(np.float32)
                    baseline       = abs(calib['T_rgbR'][0].astype(np.float32))*0.001 # convert to the meter scale
                elif sensor == "nir":
                    intrinsics     = calib['K_nirL'].astype(np.float32)
                    extrinsics_L2R = np.concatenate([calib['R_nirR'],calib['T_nirR']*0.001], axis=1).astype(np.float32)
                    baseline       = abs(calib['T_nirR'][0].astype(np.float32))*0.001
                elif sensor == "thr":
                    intrinsics     = calib['K_thrL'].astype(np.float32)
                    extrinsics_L2R = np.concatenate([calib['R_thrR'],calib['T_thrR']*0.001], axis=1).astype(np.float32)
                    baseline       = abs(calib['T_thrR'][0].astype(np.float32))*0.001

                img_list_left      = sorted((self.root/"sync_data"/seq/sensor/"img_left").files('*.png'))
                img_list_right     = sorted((self.root/"sync_data"/seq/sensor/"img_right").files('*.png'))

                # crawl the data path
                init_offset = demi_length*set_interval
                for i in range(init_offset, len(img_list_left)-init_offset):
                    # file name is all same across the folders (left, right, depth, depth_filterd, intensity, odom)
                    tgt_name  = img_list_left[i].name[:-4]
                    depth_in  = self.root/"proj_depth"/seq/sensor/"depth"/(tgt_name + '.png')
                    inten_in  = self.root/"proj_depth"/seq/sensor/"intensity"/(tgt_name + '.png')
                    depth_gt  = self.root/"proj_depth"/seq/sensor/"depth_filtered"/(tgt_name + '.png')

                    # create a dictionary containing information about the target and reference images, depth maps, etc.
                    sample = {'intrinsics': intrinsics,
                              'tgt_img_left': img_list_left[i], 'tgt_img_right': img_list_right[i],
                              'ref_imgs_left': [], 'ref_imgs_right': [],
                              'tgt_depth_in' : depth_in, 'tgt_depth_gt' : depth_gt,
                              'tgt_inten_in' : inten_in, 'ref_intens_in' : [],
                              'ref_depths_in' : [], 'ref_depths_gt' : [],
                              'baseline' : baseline, 'extrinsics_L2R' : extrinsics_L2R,
                             }

                    # Loop over the neighboring images to create the reference image list for the central image
                    for j in shifts:
                        ref_name       = img_list_left[i+j].name[:-4]
                        depth_in_  = self.root/"proj_depth"/seq/sensor/"depth"/(ref_name + '.png')
                        inten_in_  = self.root/"proj_depth"/seq/sensor/"intensity"/(ref_name + '.png')
                        depth_gt_  = self.root/"proj_depth"/seq/sensor/"depth_filtered"/(ref_name + '.png')

                        # append reference image, depth map, etc. to the sample dictionary
                        sample['ref_imgs_left'].append(img_list_left[i+j])
                        sample['ref_imgs_right'].append(img_list_right[i+j])
                        sample['ref_depths_in'].append(depth_in_)
                        sample['ref_intens_in'].append(inten_in_)
                        sample['ref_depths_gt'].append(depth_gt_)

                    sample_set.append(sample)

            # Subsampling the list of images according to the sampling step
            sample_set  = sample_set[0:-1:sampling_step]
            sample_sets[sensor] = sample_set
        self.samples = sample_sets

    def crawl_folders_pose(self, sampling_step, set_length, set_interval):
        # define shifts to select reference frames
        demi_length = (set_length-1)//2
        shift_range = np.array([set_interval*i for i in range(-demi_length, demi_length + 1)]).reshape(1, -1)

        # crawl the request modality list
        sensor_list = []
        if isinstance(self.modality, list):
            for modal in self.modality:
                sensor_list.append(modal)
        else:
            sensor_list.append(self.modality)

        # iterate over each sensor modalitiy
        sample_sets = {}
        for sensor in sensor_list:
            # create an empty list to store samples for this sensor modality
            sample_set = []
            for seq in self.seq_list: # iterate over each folder
                calib_path = osp.join(self.root, "sync_data", seq, "calib.npy")
                calib = np.load(calib_path, allow_pickle=True).item()

                img_list_left      = sorted((self.root/"sync_data"/seq/sensor/"img_left").files('*.png'))
                img_list_right     = sorted((self.root/"sync_data"/seq/sensor/"img_right").files('*.png'))

                # construct N-snippet sequences (note: N=set_length)
                init_offset = demi_length*set_interval
                tgt_indices = np.arange(init_offset, len(img_list_left) - init_offset).reshape(-1, 1)
                snippet_indices = shift_range + tgt_indices

                for indices in snippet_indices :
                    sample = {'imgs' : [], 'poses' : []}
                    for i in indices :
                        tgt_name = img_list_left[i].name[:-4]
                        pose  = self.root/"odom"/seq/sensor/(tgt_name + '.txt')
                        sample['imgs'].append(img_list_left[i])
                        sample['poses'].append(pose)
                    sample_set.append(sample)

            # Subsampling the list of images according to the sampling step
            sample_set  = sample_set[0:-1:sampling_step]
            sample_sets[sensor] = sample_set

        self.samples = sample_sets

    def depth2disp(self, depth, focal, baseline):
        min_depth = 1e-3
        mask = (depth < min_depth)

        disp = baseline * focal / (depth +1e-10)
        disp[mask] = 0.
        return disp

    def get_extrinsic(self):
        return self.extrinsics

    # For monocular depth estimation
    def get_data_MonoDepth(self, index, modality):
        sample = self.samples[modality][index]

        tgt_img = load_as_float_img(sample['tgt_img_left'])
        tgt_depth_gt = load_as_float_depth(sample['tgt_depth_gt'])/256.0

        result = {}
        result["tgt_image"]    = tgt_img
        result["tgt_depth_gt"] = tgt_depth_gt
        return result

    # For stereo matching
    def get_data_StereoMatching(self, index, modality):
        sample = self.samples[modality][index]

        tgt_img_left  = load_as_float_img(sample['tgt_img_left'])
        tgt_img_right = load_as_float_img(sample['tgt_img_right'])
        tgt_depth_gt  = load_as_float_depth(sample['tgt_depth_gt'])/256.0
        depth_gt_path = sample['tgt_depth_gt']

        result = {}
        result["depth_gt_path"]  = depth_gt_path
        result["tgt_left"]       = tgt_img_left
        result["tgt_right"]      = tgt_img_right
        result["tgt_disp_gt"]    = torch.as_tensor(self.depth2disp(tgt_depth_gt,\
                                     focal=torch.as_tensor(np.copy(sample['intrinsics'][0,0])),\
                                     baseline=torch.as_tensor(sample['baseline'])))
        return result

    # For self-supervised monocular depth estimation
    def get_data_MultiViewImg(self, index, modality):
        sample = self.samples[modality][index]

        tgt_img  = load_as_float_img(sample['tgt_img_left'])
        ref_imgs = [load_as_float_img(ref_img) for ref_img in sample['ref_imgs_left']]

        result = {}
        result["tgt_image"]     = tgt_img
        result["ref_images"]    = ref_imgs
        result["intrinsics"]    = np.copy(sample['intrinsics'])
        return result

    # For multi-view pose estimation
    def get_data_Odometry(self, index, modality):
        sample = self.samples[modality][index]

        tgt_imgs = [load_as_float_img(img) for img in sample['imgs']]
        pose    = np.stack([np.genfromtxt(pose).astype(np.float64).reshape(4,4)[:3,:] for pose in sample['poses']]) # 3x4

        # uncomment if you need pose w.r.t img 0 within the list "tgt_imgs"
        # first_pose = poses[0]
        # poses[:,:,-1] -= first_pose[:,-1]
        # compensated_poses = np.linalg.inv(first_pose[:,:3]) @ poses

        result = {}
        result["image"]    = tgt_imgs
        result["pose"]     = torch.as_tensor(pose) # Abloste pose (w.r.t first image of the sequence)
        return result

class StereoDataset(data.Dataset):
    def __init__(self, aug_params=None, sparse=False, reader=None):
        self.augmentor = None
        self.sparse = sparse
        self.img_pad = aug_params.pop("img_pad", None) if aug_params is not None else None
        if aug_params is not None and "crop_size" in aug_params:
            if sparse:
                self.augmentor = SparseFlowAugmentor(**aug_params)
            else:
                self.augmentor = FlowAugmentor(**aug_params)

        if reader is None:
            self.disparity_reader = frame_utils.read_gen
        else:
            self.disparity_reader = reader

        self.is_test = False
        self.init_seed = False
        self.flow_list = []
        self.disparity_list = []
        self.image_list = []
        self.extra_info = []

    def __getitem__(self, index):

        if self.is_test:
            img1 = frame_utils.read_gen(self.image_list[index][0])
            img2 = frame_utils.read_gen(self.image_list[index][1])
            img1 = np.array(img1).astype(np.uint8)[..., :3]
            img2 = np.array(img2).astype(np.uint8)[..., :3]
            img1 = torch.from_numpy(img1).permute(2, 0, 1).float()
            img2 = torch.from_numpy(img2).permute(2, 0, 1).float()
            return img1, img2, self.extra_info[index]

        if not self.init_seed:
            worker_info = torch.utils.data.get_worker_info()
            if worker_info is not None:
                torch.manual_seed(worker_info.id)
                np.random.seed(worker_info.id)
                random.seed(worker_info.id)
                self.init_seed = True

        index = index % len(self.image_list)
        disp = self.disparity_reader(self.disparity_list[index])
        if isinstance(disp, tuple):
            disp, valid = disp
        else:
            valid = disp < 512

        img1 = frame_utils.read_gen(self.image_list[index][0])
        img2 = frame_utils.read_gen(self.image_list[index][1])

        img1 = np.array(img1).astype(np.uint8)
        img2 = np.array(img2).astype(np.uint8)




        disp = np.array(disp).astype(np.float32)
        # flow = np.stack([-disp, np.zeros_like(disp)], axis=-1)
        flow = np.stack([disp, np.zeros_like(disp)], axis=-1)


        # grayscale images
        if len(img1.shape) == 2:
            img1 = np.tile(img1[..., None], (1, 1, 3))
            img2 = np.tile(img2[..., None], (1, 1, 3))
        else:
            img1 = img1[..., :3]
            img2 = img2[..., :3]

        if self.augmentor is not None:
            if self.sparse:
                img1, img2, flow, valid = self.augmentor(img1, img2, flow, valid)
            else:
                img1, img2, flow = self.augmentor(img1, img2, flow)

        img1 = torch.from_numpy(img1).permute(2, 0, 1).float()
        img2 = torch.from_numpy(img2).permute(2, 0, 1).float()
        flow = torch.from_numpy(flow).permute(2, 0, 1).float()

        if self.sparse:
            valid = torch.from_numpy(valid)
        else:
            valid = (flow[0].abs() < 512) & (flow[1].abs() < 512) ####be careful

        if self.img_pad is not None:
            padH, padW = self.img_pad
            img1 = F.pad(img1, [padW] * 2 + [padH] * 2)
            img2 = F.pad(img2, [padW] * 2 + [padH] * 2)

        flow = flow[:1]

        ###turn img1 and img2 into grayscale images and rescale to 0~40
        img1_grey = (0.299*img1[0,:,:] + 0.587*img1[1,:,:] + 0.114*img1[2,:,:]).unsqueeze(0) / 255 * 40
        img2_grey = (0.299*img2[0,:,:] + 0.587*img2[1,:,:] + 0.114*img2[2,:,:]).unsqueeze(0) / 255 * 40
        return img1_grey, img2_grey, flow, valid.float()

    def __mul__(self, v):
        copy_of_self = copy.deepcopy(self)
        copy_of_self.flow_list = v * copy_of_self.flow_list
        copy_of_self.image_list = v * copy_of_self.image_list
        copy_of_self.disparity_list = v * copy_of_self.disparity_list
        copy_of_self.extra_info = v * copy_of_self.extra_info
        return copy_of_self

    def __len__(self):
        return len(self.image_list)


class SceneFlowDatasets(StereoDataset):
    def __init__(self,aug_params=None, root='datasets/SceneFlow', dstype='frames_cleanpass', things_test=False):
        super(SceneFlowDatasets, self).__init__(aug_params)
        self.root = root
        self.dstype = dstype
        if things_test:
            self._add_things("TEST")
        else:
            self._add_things("TRAIN")
            self._add_monkaa()
            self._add_driving()

    def _add_things(self, split='TRAIN'):
        """ Add FlyingThings3D data """

        original_length = len(self.disparity_list)
        root = osp.join(self.root, 'FlyingThings3D')
        left_images = sorted(glob(osp.join(root, self.dstype, split, '*/*/left/*.png')))
        right_images = [im.replace('left', 'right') for im in left_images]
        disparity_images = [im.replace(self.dstype, 'disparity').replace('.png', '.pfm') for im in left_images]

        # Choose a random subset of 400 images for validation
        state = np.random.get_state()
        np.random.seed(1000)
        val_idxs = set(np.random.permutation(len(left_images))[:400])
        np.random.set_state(state)

        for idx, (img1, img2, disp) in enumerate(zip(left_images, right_images, disparity_images)):
            if (split == 'TEST' and idx in val_idxs) or split == 'TRAIN':
                self.image_list += [[img1, img2]]
                self.disparity_list += [disp]
        logging.info(f"Added {len(self.disparity_list) - original_length} from FlyingThings {self.dstype}")

    def _add_monkaa(self):
        """ Add FlyingThings3D data """

        original_length = len(self.disparity_list)
        root = osp.join(self.root, 'Monkaa')
        left_images = sorted(glob(osp.join(root, self.dstype, '*/left/*.png')))
        right_images = [image_file.replace('left', 'right') for image_file in left_images]
        disparity_images = [im.replace(self.dstype, 'disparity').replace('.png', '.pfm') for im in left_images]

        for img1, img2, disp in zip(left_images, right_images, disparity_images):
            self.image_list += [[img1, img2]]
            self.disparity_list += [disp]
        logging.info(f"Added {len(self.disparity_list) - original_length} from Monkaa {self.dstype}")

    def _add_driving(self):
        """ Add FlyingThings3D data """

        original_length = len(self.disparity_list)
        root = osp.join(self.root, 'Driving')
        left_images = sorted(glob(osp.join(root, self.dstype, '*/*/*/left/*.png')))
        right_images = [image_file.replace('left', 'right') for image_file in left_images]
        disparity_images = [im.replace(self.dstype, 'disparity').replace('.png', '.pfm') for im in left_images]

        for img1, img2, disp in zip(left_images, right_images, disparity_images):
            self.image_list += [[img1, img2]]
            self.disparity_list += [disp]
        logging.info(f"Added {len(self.disparity_list) - original_length} from Driving {self.dstype}")


class ETH3D(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/ETH3D', split='training'):
        super(ETH3D, self).__init__(aug_params, sparse=True)

        image1_list = sorted(glob(osp.join(root, f'two_view_{split}/*/im0.png')))
        image2_list = sorted(glob(osp.join(root, f'two_view_{split}/*/im1.png')))
        disp_list = sorted(glob(osp.join(root, 'two_view_training_gt/*/disp0GT.pfm'))) if split == 'training' else [
                                                                                                                       osp.join(
                                                                                                                           root,
                                                                                                                           'two_view_training_gt/playground_1l/disp0GT.pfm')] * len(
            image1_list)

        for img1, img2, disp in zip(image1_list, image2_list, disp_list):
            self.image_list += [[img1, img2]]
            self.disparity_list += [disp]


class SintelStereo(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/SintelStereo'):
        super().__init__(aug_params, sparse=True, reader=frame_utils.readDispSintelStereo)

        image1_list = sorted(glob(osp.join(root, 'training/*_left/*/frame_*.png')))
        image2_list = sorted(glob(osp.join(root, 'training/*_right/*/frame_*.png')))
        disp_list = sorted(glob(osp.join(root, 'training/disparities_8_6_96/*/frame_*.png'))) * 2

        for img1, img2, disp in zip(image1_list, image2_list, disp_list):
            assert img1.split('/')[-2:] == disp.split('/')[-2:]
            self.image_list += [[img1, img2]]
            self.disparity_list += [disp]


class FallingThings(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/FallingThings'):
        super().__init__(aug_params, reader=frame_utils.readDispFallingThings)
        assert os.path.exists(root)

        with open(os.path.join(root, 'filenames.txt'), 'r') as f:
            filenames = sorted(f.read().splitlines())

        image1_list = [osp.join(root, e) for e in filenames]
        image2_list = [osp.join(root, e.replace('left.jpg', 'right.jpg')) for e in filenames]
        disp_list = [osp.join(root, e.replace('left.jpg', 'left.depth.png')) for e in filenames]

        for img1, img2, disp in zip(image1_list, image2_list, disp_list):
            self.image_list += [[img1, img2]]
            self.disparity_list += [disp]


class TartanAir(StereoDataset):
    def __init__(self, aug_params=None, root='/mnt/data2/Dataset/TartanAir', keywords=[]):
        super().__init__(aug_params, reader=frame_utils.readDispTartanAir)
        assert os.path.exists(root)

        with open(os.path.join(root, 'tartanair_filenames.txt'), 'r') as f:
            filenames = sorted(list(filter(lambda s: 'seasonsforest_winter/Easy' not in s, f.read().splitlines())))
            for kw in keywords:
                filenames = sorted(list(filter(lambda s: kw in s.lower(), filenames)))

        image1_list = [osp.join(root, e) for e in filenames]
        image2_list = [osp.join(root, e.replace('_left', '_right')) for e in filenames]
        disp_list = [osp.join(root, e.replace('image_left', 'depth_left').replace('left.png', 'left_depth.npy')) for e
                     in filenames]

        for img1, img2, disp in zip(image1_list, image2_list, disp_list):
            self.image_list += [[img1, img2]]
            self.disparity_list += [disp]


class TartanAir_listFile(StereoDataset):
    def __init__(self, aug_params=None, root='/mnt/data2/Dataset/TartanAir', keywords=[]):
        super().__init__(aug_params, reader=frame_utils.readDispTartanAir)
        assert os.path.exists(root)
        # root = root + '/' + root.split('_')[-1]

        image1_list = sorted(glob(osp.join(root, f'*/*/image_left/*.png')))
        image2_list = sorted(glob(osp.join(root, f'*/*/image_right/*.png')))
        disp_list = sorted(glob(osp.join(root, f'*/*/depth_left/*.npy')))

        # with open(os.path.join(root, 'tartanair_filenames.txt'), 'r') as f:
        #     filenames = sorted(list(filter(lambda s: 'seasonsforest_winter/Easy' not in s, f.read().splitlines())))
        #     for kw in keywords:
        #         filenames = sorted(list(filter(lambda s: kw in s.lower(), filenames)))
        #
        # image1_list = [osp.join(root, e) for e in filenames]
        # image2_list = [osp.join(root, e.replace('_left', '_right')) for e in filenames]
        # disp_list = [osp.join(root, e.replace('image_left', 'depth_left').replace('left.png', 'left_depth.npy')) for e
        #              in filenames]

        for img1, img2, disp in zip(image1_list, image2_list, disp_list):
            self.image_list += [[img1, img2]]
            self.disparity_list += [disp]


class KITTI(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/KITTI', image_set='training'):
        super(KITTI, self).__init__(aug_params, sparse=True, reader=frame_utils.readDispKITTI)
        assert os.path.exists(root)

        image1_list = sorted(glob(os.path.join(root, image_set, 'image_2/*_10.png')))
        image2_list = sorted(glob(os.path.join(root, image_set, 'image_3/*_10.png')))
        disp_list = sorted(
            glob(os.path.join(root, 'training', 'disp_occ_0/*_10.png'))) if image_set == 'training' else [osp.join(root,
                                                                                                                   'training/disp_occ_0/000085_10.png')] * len(
            image1_list)

        for idx, (img1, img2, disp) in enumerate(zip(image1_list, image2_list, disp_list)):
            self.image_list += [[img1, img2]]
            self.disparity_list += [disp]

class KITTI_2015(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/KITTI/kitti_2015/data_scene_flow', image_set='training',
                 args=None, ):
        super(KITTI_2015, self).__init__(aug_params, sparse=True, reader=frame_utils.readDispKITTI, args=args)
        assert os.path.exists(root)

        image1_list = sorted(glob(os.path.join(root, image_set, 'image_2/*_10.png')))
        image2_list = sorted(glob(os.path.join(root, image_set, 'image_3/*_10.png')))
        disp_list = sorted(
            glob(os.path.join(root, 'training', 'disp_occ_0/*_10.png'))) if image_set == 'training' else [osp.join(root,
                                                                                                                   'training/disp_occ_0/000085_10.png')] * len(
            image1_list)

        for idx, (img1, img2, disp) in enumerate(zip(image1_list, image2_list, disp_list)):
            self.image_list += [[img1, img2]]
            self.disparity_list += [disp]
class KITTI_2012(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/KITTI/kitti_2012/data_stereo_flow', image_set='training',
                 args=None):
        super(KITTI_2012, self).__init__(aug_params, sparse=True, reader=frame_utils.readDispKITTI, args=args)
        assert os.path.exists(root)

        image1_list = sorted(glob(os.path.join(root, image_set, 'colored_0/*_10.png')))
        image2_list = sorted(glob(os.path.join(root, image_set, 'colored_1/*_10.png')))
        disp_list = sorted(
            glob(os.path.join(root, 'training', 'disp_occ/*_10.png'))) if image_set == 'training' else [osp.join(root,
                                                                                                                 'training/disp_occ_0/000085_10.png')] * len(
            image1_list)

        for idx, (img1, img2, disp) in enumerate(zip(image1_list, image2_list, disp_list)):
            self.image_list += [[img1, img2]]
            self.disparity_list += [disp]


class Middlebury(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/Middlebury', split='F'):
        super(Middlebury, self).__init__(aug_params, sparse=True, reader=frame_utils.readDispMiddlebury)
        assert os.path.exists(root)
        assert split in "FHQ"
        lines = list(map(osp.basename, glob(os.path.join(root, "MiddEval3/trainingF/*"))))
        lines = list(filter(lambda p: any(s in p.split('/') for s in Path(
            os.path.join(root, "MiddEval3/official_train.txt")).read_text().splitlines()), lines))
        image1_list = sorted([os.path.join(root, "MiddEval3", f'training{split}', f'{name}/im0.png') for name in lines])
        image2_list = sorted([os.path.join(root, "MiddEval3", f'training{split}', f'{name}/im1.png') for name in lines])
        disp_list = sorted(
            [os.path.join(root, "MiddEval3", f'training{split}', f'{name}/disp0GT.pfm') for name in lines])

        assert len(image1_list) == len(image2_list) == len(disp_list) > 0, [image1_list, split]
        for img1, img2, disp in zip(image1_list, image2_list, disp_list):
            self.image_list += [[img1, img2]]
            self.disparity_list += [disp]


def fetch_dataloader(args):
    """ Create the data loader for the corresponding trainign set """

    aug_params = {'crop_size': args.image_size, 'min_scale': args.spatial_scale[0], 'max_scale': args.spatial_scale[1],
                  'do_flip': False, 'yjitter': not args.noyjitter,}
    if hasattr(args, "saturation_range") and args.saturation_range is not None:
        aug_params["saturation_range"] = args.saturation_range
    if hasattr(args, "img_gamma") and args.img_gamma is not None:
        aug_params["gamma"] = args.img_gamma
    if hasattr(args, "do_flip") and args.do_flip is not None:
        aug_params["do_flip"] = args.do_flip

    train_dataset = None
    for dataset_name in args.train_datasets:
        if re.compile("middlebury_.*").fullmatch(dataset_name):
            new_dataset = Middlebury(aug_params, split=dataset_name.replace('middlebury_', ''))
        elif dataset_name == 'sceneflow':
            # clean_dataset = SceneFlowDatasets(aug_params, dstype='frames_cleanpass')
            final_dataset = SceneFlowDatasets(aug_params, dstype='frames_finalpass')
            # new_dataset = (clean_dataset * 4) + (final_dataset * 4)
            new_dataset = (final_dataset * 4)
            logging.info(f"Adding {len(new_dataset)} samples from SceneFlow")

        elif dataset_name == 'MS2':
            if args.pseudo_label:
                new_dataset = DataLoader_MS2(root=args.ms2_root, data_split='train', val_400=True, pseudo_label=args.pseudo_label)
                logging.info(f"Adding {len(new_dataset)} pseudo samples from MS2")
            else:
                new_dataset = DataLoader_MS2(root=args.ms2_root, data_split='train', val_400=True)
                logging.info(f"Adding {len(new_dataset)} samples from MS2")
        # elif 'kitti' in dataset_name:
        #     new_dataset = KITTI(aug_params, split=dataset_name)
        #     logging.info(f"Adding {len(new_dataset)} samples from KITTI")
        elif 'kitti_2012' in dataset_name:
            new_dataset = KITTI_2012(aug_params, image_set='training', args=args)
            logging.info(f"Adding {len(new_dataset)} samples from KITTI-2012")
        elif 'kitti_2015' in dataset_name:
            new_dataset = KITTI_2015(aug_params, image_set='training', args=args)
            logging.info(f"Adding {len(new_dataset)} samples from KITTI-2015")
        elif dataset_name == 'sintel_stereo':
            new_dataset = SintelStereo(aug_params) * 140
            logging.info(f"Adding {len(new_dataset)} samples from Sintel Stereo")
        elif dataset_name == 'falling_things':
            new_dataset = FallingThings(aug_params) * 5
            logging.info(f"Adding {len(new_dataset)} samples from FallingThings")
        elif dataset_name.startswith('tartan_air'):
            new_dataset = TartanAir(aug_params, keywords=dataset_name.split('_')[2:])
            logging.info(f"Adding {len(new_dataset)} samples from Tartain Air")
        train_dataset = new_dataset if train_dataset is None else train_dataset + new_dataset

    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_dataset,
            num_replicas=torch.cuda.device_count(),
            rank=args.local_rank)
    else:
        train_sampler = None
    shuffle = False if args.distributed else True
    train_loader = data.DataLoader(train_dataset, batch_size=args.batch_size,
                                   pin_memory=True, shuffle=shuffle,
                                   num_workers=args.num_workers, drop_last=True,
                                   sampler=train_sampler)

    logging.info('Training with %d image pairs' % len(train_dataset))
    return train_loader, train_sampler