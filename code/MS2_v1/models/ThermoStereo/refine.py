import torch
import torch.nn.functional as F
import torch.nn as nn
from spatial_correlation_sampler import SpatialCorrelationSampler

class ConvBlock(torch.nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride, padding):
        super(ConvBlock, self).__init__()

        self.conv = torch.nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, padding_mode='zeros', bias=True)
        self.relu = torch.nn.LeakyReLU(negative_slope=0.1, inplace=False)

    def forward(self, x):
        return self.relu(self.conv(x))

class ChannelAttentionEnhancement(nn.Module): ##inp
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttentionEnhancement, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(nn.Conv2d(in_planes, in_planes // 16, 1, bias=False),
                               nn.ReLU(),
                               nn.Conv2d(in_planes // 16, in_planes, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttentionExtractor(nn.Module): ##att
    def __init__(self, kernel_size=7):
        super(SpatialAttentionExtractor, self).__init__()

        self.samconv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.samconv(x)
        return self.sigmoid(x)

class Refine(torch.nn.Module):
    def __init__(self, feature_dim, patch_size, num_layers):
        super(Refine, self).__init__()

        self.patch_size = patch_size

        self.correlation_sampler = SpatialCorrelationSampler(kernel_size=1, patch_size=patch_size, stride=1, padding=0, dilation=1)

        # self.conv1 = ConvBlock(patch_size**2+feature_dim+1, 96, kernel_size=3, stride=1, padding=1)
        self.small_conv1 = ConvBlock(patch_size**2+feature_dim+1, 96, kernel_size=1, stride=1, padding=0)
        self.large_conv1 = ConvBlock(patch_size**2+feature_dim+1, 96, kernel_size=3, stride=1, padding=1)



        self.conv_layers = torch.nn.ModuleList([ConvBlock(96, 96, kernel_size=3, stride=1, padding=1)
                                                for i in range(num_layers)])


        # self.conv2 = ConvBlock(96, 64, kernel_size=3, stride=1, padding=1)
        # self.conv3 = ConvBlock(64, 32, kernel_size=3, stride=1, padding=1)
        self.small_conv2 = ConvBlock(96, 64, kernel_size=1, stride=1, padding=0)
        self.small_conv3 = ConvBlock(64, 32, kernel_size=1, stride=1, padding=0)
        self.large_conv2 = ConvBlock(96, 64, kernel_size=3, stride=1, padding=1)
        self.large_conv3 = ConvBlock(64, 32, kernel_size=3, stride=1, padding=1)
        self.conv4 = torch.nn.Conv2d(32, 1, kernel_size=3, stride=1, padding=1, padding_mode='zeros', bias=True)

    def forward(self, feature_0, feature_1, flow_0,attn_map = None):

        b, c, h, w = feature_0.shape

        attn = self.correlation_sampler(feature_0, feature_1).view(b, -1, h, w)
    # attn = F.softmax(attn, dim=1)

        x = torch.cat([attn, feature_0, flow_0], dim=1)


        # x = self.conv1(x)
        x = self.small_conv1(x) * attn_map + self.large_conv1(x) * (1-attn_map)

        for layer in self.conv_layers:
            x = layer(x)

        # x = self.conv2(x)
        # x = self.conv3(x)
        x = self.small_conv2(x) * attn_map + self.large_conv2(x) * (1-attn_map)
        x = self.small_conv3(x) * attn_map + self.large_conv3(x) * (1-attn_map)

        return self.conv4(x)