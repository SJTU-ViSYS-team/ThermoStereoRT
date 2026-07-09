import torch
import torch.nn.functional as F
import torch.nn as nn

from . import backbone
from . import transformer
from . import matching
from . import refine
from . import upsample
from . import utils
from .aggregation import Aggregation
from . import config

def convbn_3d(in_channels, out_channels, kernel_size, stride, pad):
    return nn.Sequential(nn.Conv3d(in_channels, out_channels, kernel_size = kernel_size, stride=stride,
    padding=pad, bias=False),
    nn.BatchNorm3d(out_channels))

class hourglass(nn.Module):
    def __init__(self, in_channels):
        super(hourglass, self).__init__()
        self.conv1 = nn.Sequential(convbn_3d(in_channels, in_channels*2,3,2,1),
        nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(convbn_3d(in_channels*2, in_channels*2,3,1,1),
        nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(convbn_3d(in_channels*2, in_channels*4,3,2,1),
        nn.ReLU(inplace=True))
        self.conv4 = nn.Sequential(convbn_3d(in_channels*4, in_channels*4,3,1,1),
        nn.ReLU(inplace=True))
        self.conv5 = nn.Sequential(nn.ConvTranspose3d(in_channels*4, in_channels*2,3,padding=1,output_padding=1,stride=2,bias=False),
        nn.BatchNorm3d(in_channels*2))
        self.conv6 = nn.Sequential(nn.ConvTranspose3d(in_channels*2, in_channels,3,padding=1,output_padding=1,stride=2,bias=False),
        nn.BatchNorm3d(in_channels))
        self.redir1 = convbn_3d(in_channels, in_channels, kernel_size=1,stride=1,pad=0)
        self.redir2 = convbn_3d(in_channels*2, in_channels*2, kernel_size=1,stride=1,pad=0)

    def forward(self, x):
        conv1 = self.conv1(x)
        conv2 = self.conv2(conv1)

        conv3 = self.conv3(conv2)
        conv4 = self.conv4(conv3)

        conv5 = F.relu(self.conv5(conv4)+ self.redir2(conv2), inplace=True)
        conv6 = F.relu(self.conv6(conv5)+ self.redir1(x), inplace=True)

        return conv6
class ThermoStereo(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.maxdisp=64
        self.backbone = backbone.CNNEncoder(config.feature_dim)
        self.cross_attn_s16 = transformer.FeatureAttention(config.feature_dim+1, num_layers=2, bidir=True, ffn=True, ffn_dim_expansion=1, post_norm=True)
        self.matching_s4 = matching.Matching_disp()

        # self.flow_attn_s16 = transformer.DispAttention(config.feature_dim+1)
        self.cost_agg = Aggregation(in_channels=64//4,
                                            left_att=True,
                                            blocks=[1,2,4],
                                            expanse_ratio=4,
                                            backbone_channels=[config.feature_dim+1]*3)
        # self.merge_s8 = torch.nn.Sequential(torch.nn.Conv2d((config.feature_dim+1) * 2, config.feature_dim * 2, kernel_size=3, stride=1, padding=1, bias=False),
        #                                       torch.nn.GELU(),
        #                                       torch.nn.Conv2d(config.feature_dim * 2, config.feature_dim, kernel_size=3, stride=1, padding=1, bias=False))

        self.merge_s4 = torch.nn.Sequential(torch.nn.Conv2d(config.feature_dim * 2+1+1, config.feature_dim * 2, kernel_size=3, stride=1, padding=1, bias=False),
                                              torch.nn.GELU(),
                                              torch.nn.Conv2d(config.feature_dim * 2, config.feature_dim, kernel_size=3, stride=1, padding=1, bias=False))

        self.refine_s4 = refine.Refine(config.feature_dim, patch_size=7, num_layers=6)

        # self.conv_s8 = backbone.ConvBlock(1, config.feature_dim, kernel_size=8, stride=8, padding=0)
        self.conv_s4 = backbone.ConvBlock(1, config.feature_dim, kernel_size=8, stride=4, padding=2)
        self.upsample_s1 = upsample.UpSample_disp(config.feature_dim, upsample_factor=4)
        self.sam = refine.SpatialAttentionExtractor()
        self.cam = refine.ChannelAttentionEnhancement(config.feature_dim)

        for p in self.parameters():
            if p.dim() > 1:
                torch.nn.init.xavier_uniform_(p)

    def init_bhw(self, batch_size, height, width):

        self.backbone.init_pos_12(batch_size, height//4, width//4)
        self.matching_s4.init_grid(batch_size, height//8, width//8)
        self.img_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
        self.img_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    def disparity_regression(self,x,maxdisp):
        assert len(x.shape) == 4
        disp_values = torch.arange(0, maxdisp, dtype=x.dtype, device = x.device)
        disp_values = disp_values.view(1, maxdisp, 1, 1)
        return torch.sum(x * disp_values, 1 ,keepdim=True)

    # def forward(self, img0, img1):
    def forward(self, img0, img1, test_mode=False):

        flow_list = []

        # img0 = utils.normalize_img(img0, self.img_mean, self.img_std)
        # img1 = utils.normalize_img(img1, self.img_mean, self.img_std)
        # img0/=255.
        # img1/=255.

        feature0_s4, feature0_s8, feature0_s16 = self.backbone(img0) #B, C+1, H, W
        feature1_s4, feature1_s8, feature1_s16 = self.backbone(img1)

        feature0_s16, feature1_s16 = self.cross_attn_s16(feature0_s16, feature1_s16)
        gwc_vol4 = self.matching_s4.correlation_volume(feature0_s4, feature1_s4, self.maxdisp//4)

        out1 = self.cost_agg(gwc_vol4,[feature0_s4,feature0_s8,feature0_s16])

        flow0 = F.softmax(out1, dim=1)

        flow0 = self.disparity_regression(flow0, self.maxdisp//4)

        # feature0_s16 = self.linear1(feature0_s16)
        # feature1_s16 = self.linear1(feature1_s16)

        # flow0 = self.matching_s16.global_correlation_softmax(feature0_s16, feature1_s16)# [B, 2, H, W]->[B, 1, H, W]
        # gwc_vol16 = self.matching_s16.gwc_cost(feature0_s16, feature1_s16, config.feature_dim//4, self.maxdisp//16)

        feature0_s8 = F.interpolate(feature0_s8, scale_factor=2, mode='nearest')
        feature1_s8 = F.interpolate(feature1_s8, scale_factor=2, mode='nearest')

        feature0_s4 = self.merge_s4(torch.cat([feature0_s4, feature0_s8], dim=1))
        feature1_s4 = self.merge_s4(torch.cat([feature1_s4, feature1_s8], dim=1)) #b c h w


        # flow0 = self.flow_attn_s16(feature0_s16, flow0) # [B,1,H,W]

        attn_s4 = self.sam(self.cam(feature0_s4))
        delta_flow = self.refine_s4(feature0_s4, utils.disp_warp(feature1_s4, -flow0), -flow0,attn_s4) #b,1,h,w
        # flow0 = flow0 + delta_flow
        flow0 = flow0 - delta_flow#better
        if self.training:
            up_flow0 = F.interpolate(flow0, scale_factor=4, mode='bilinear', align_corners=True) * 4
            flow_list.append(up_flow0)

        feature0_s4 = self.conv_s4(img0)

        flow0 = self.upsample_s1(feature0_s4, flow0)
        flow_list.append(flow0)

        # return flow_list
        est_bundle = {}
        # est_bundle["disp_pred"] = flow_list[-1][:,0,:,:].unsqueeze(1)
        est_bundle["disp_preds"] = flow_list
        # print(flow_list[-1].shape)#[4,2,.,.]
        # sys.exit()
        return est_bundle
