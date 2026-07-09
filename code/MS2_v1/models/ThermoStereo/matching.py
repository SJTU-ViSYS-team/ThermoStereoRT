import torch.nn.functional as F

from . import utils


class Matching:

    def init_grid(self, batch_size, height, width):
        self.grid = utils.coords_grid(batch_size, height, width).cuda()  # [B, 2, H, W]
        self.flatten_grid = self.grid.view(batch_size, 2, -1).permute(0, 2, 1)  # [B, H*W, 2]

    def global_correlation_softmax(self, feature0, feature1):

        b, c, h, w = feature0.shape

        feature0 = feature0.flatten(-2).permute(0, 2, 1) #b, h*w, c
        feature1 = feature1.flatten(-2).permute(0, 2, 1)

        correspondence = F.scaled_dot_product_attention(feature0, feature1, self.flatten_grid) #b, h*w, 2

        correspondence = correspondence.view(b, h, w, 2).permute(0, 3, 1, 2)  # [B, 2, H, W]

        flow = correspondence - self.grid

        return flow

class Matching_disp:

    def init_grid(self, batch_size, height, width):
        self.grid = utils.coords_grid_disp(batch_size, height, width).cuda()  # [B, 1, H, W]
        self.flatten_grid = self.grid.permute(0, 2, 3, 1).view(batch_size*height, width,1)  # [B*H, W, 1]

    def global_correlation_softmax(self, feature0, feature1):

        b, c, h, w = feature0.shape

        feature0 = feature0.permute(0, 2, 3, 1).reshape(b*h, w, c) #b*h, w, c
        feature1 = feature1.permute(0, 2, 3, 1).reshape(b*h, w, c)

        correspondence = F.scaled_dot_product_attention(feature0, feature1, self.flatten_grid) #b*h, w, 1

        correspondence = correspondence.view(b, h, w, 1).permute(0, 3, 1, 2)  # [B, 1, H, W]

        disp = correspondence - self.grid

        return disp

    def gwc_cost(self,fmap1,fmap2, num_groups,maxdisp):
        B,C,H,W = fmap1.shape
        volume = fmap1.new_zeros([B, num_groups, maxdisp, H, W])
        for i in range(maxdisp):
            if i > 0:
                volume[:, :, i, :, i:] = self.groupwise_correlation(fmap1[:, :, :, i:],
                                                                    fmap2[:, :, :, :-i],
                                                                    num_groups)
            else:
                volume[:, :, i, :, :] = self.groupwise_correlation(fmap1, fmap2, num_groups)
        volume = volume.contiguous()
        return volume

    def concat_cost(self,map1,fmap2,maxdisp):
        B,C,H,W = fmap1.shape
        volume = fmap1.new_zeros([B, 2*C, maxdisp, H, W])
        for i in range(maxdisp):
            if i > 0:
                volume[:, :C, i, :, i:] = fmap1[:, :, :, i:]
                volume[:, C:, i, :, i:] = fmap2[:, :, :, :-i]
            else:
                volume[:, :C, i, :, :] = fmap1
                volume[:, C:, i, :, :] = fmap2
        volume = volume.contiguous()

    def groupwise_correlation(self, fea1, fea2, num_groups):
        B, C, H, W = fea1.shape
        assert C % num_groups == 0
        channels_per_group = C // num_groups
        cost = (fea1 * fea2).view([B, num_groups, channels_per_group, H, W]).mean(dim=2)
        assert cost.shape == (B, num_groups, H, W)
        return cost
    def correlation_volume(self,left_feature, right_feature, max_disp):
        b, c, h, w = left_feature.size()
        cost_volume = left_feature.new_zeros(b, max_disp, h, w)
        for i in range(max_disp):
            if i > 0:
                cost_volume[:, i, :, i:] = (left_feature[:, :, :, i:] * right_feature[:, :, :, :-i]).mean(dim=1)
            else:
                cost_volume[:, i, :, :] = (left_feature * right_feature).mean(dim=1)
        cost_volume = cost_volume.contiguous()
        return cost_volume