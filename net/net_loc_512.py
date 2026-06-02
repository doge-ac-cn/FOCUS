# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


if __name__ == '__main__':
    import os
    import sys

    sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../../')

from testing.net.component_c import init_modules
from testing.net.component_b import create_conv_block, create_conv_block_k1, create_conv_block_k2, create_conv_block_k3
from testing.net.component_b import RfbBlock3d
from testing.net.component_b import ResBasicBlock3d, ResBottleneck3d, UpBlock3d


class FPN(nn.Module):
    def __init__(self, n_channels, n_base_filters, use_mask=False):
        super(FPN, self).__init__()

        self.use_mask = use_mask

        self.down_level1 = nn.Sequential(
            create_conv_block_k3(n_channels, 1 * n_base_filters),
            create_conv_block_k3(1 * n_base_filters, 1 * n_base_filters)
        )

        self.down_level2 = nn.Sequential(
            nn.MaxPool3d(kernel_size=2, stride=2),
            ResBasicBlock3d(1 * n_base_filters, 2 * n_base_filters),
            ResBasicBlock3d(2 * n_base_filters, 2 * n_base_filters)
        )

        self.down_level3 = nn.Sequential(
            nn.MaxPool3d(kernel_size=2, stride=2),
            ResBasicBlock3d(2 * n_base_filters, 4 * n_base_filters),
            ResBasicBlock3d(4 * n_base_filters, 4 * n_base_filters),
            ResBasicBlock3d(4 * n_base_filters, 4 * n_base_filters)
        )

        self.down_level4 = nn.Sequential(
            nn.MaxPool3d(kernel_size=2, stride=2),
            ResBasicBlock3d(4 * n_base_filters, 4 * n_base_filters),
            ResBasicBlock3d(4 * n_base_filters, 4 * n_base_filters),
            ResBasicBlock3d(4 * n_base_filters, 8 * n_base_filters)
        )

        self.down_level5 = nn.Sequential(
            nn.MaxPool3d(kernel_size=2, stride=2),
            ResBasicBlock3d(8 * n_base_filters, 4 * n_base_filters),
            ResBasicBlock3d(4 * n_base_filters, 4 * n_base_filters),
            ResBasicBlock3d(4 * n_base_filters, 8 * n_base_filters)
        )

        self.down_level6 = nn.Sequential(
            create_conv_block_k3(8 * n_base_filters, 8 * n_base_filters, stride=2)
        )

        self.down_level7 = nn.Sequential(
            create_conv_block_k3(8 * n_base_filters, 8 * n_base_filters, stride=2)
        )

        self.down_level8 = nn.Sequential(
            create_conv_block_k2(8 * n_base_filters, 8 * n_base_filters, bn=False)
        )

        self.up_level7 = UpBlock3d(8 * n_base_filters, 8 * n_base_filters, 8 * n_base_filters)
        self.up_level6 = UpBlock3d(8 * n_base_filters, 8 * n_base_filters, 8 * n_base_filters)
        self.up_level5 = UpBlock3d(8 * n_base_filters, 8 * n_base_filters, 8 * n_base_filters)
        self.up_level4 = UpBlock3d(8 * n_base_filters, 8 * n_base_filters, 8 * n_base_filters)
        self.up_level3 = UpBlock3d(8 * n_base_filters, 4 * n_base_filters, 4 * n_base_filters)
        if self.use_mask:
            self.up_level2 = UpBlock3d(4 * n_base_filters, 2 * n_base_filters, 2 * n_base_filters)
            self.up_level1 = UpBlock3d(2 * n_base_filters, 1 * n_base_filters, 1 * n_base_filters)

            self.rfb_level3 = RfbBlock3d(4 * n_base_filters, 4 * n_base_filters)
            self.rfb_level2 = RfbBlock3d(2 * n_base_filters, 2 * n_base_filters)

    def forward(self, x):
        down_out1 = self.down_level1(x)
        down_out2 = self.down_level2(down_out1)
        down_out3 = self.down_level3(down_out2)
        down_out4 = self.down_level4(down_out3)
        down_out5 = self.down_level5(down_out4)
        down_out6 = self.down_level6(down_out5)
        down_out7 = self.down_level7(down_out6)
        down_out8 = self.down_level8(down_out7)

        out8 = down_out8
        out7 = self.up_level7(out8, down_out7)
        out6 = self.up_level6(out7, down_out6)
        out5 = self.up_level5(out6, down_out5)
        out4 = self.up_level4(out5, down_out4)
        out3 = self.up_level3(out4, down_out3)
        out2 = down_out2
        out1 = down_out1
        if self.use_mask:
            out2 = self.up_level2(out3, down_out2)
            out1 = self.up_level1(out2, down_out1)

            out3 = out3 + self.rfb_level3(down_out3)
            out2 = out2 + self.rfb_level2(down_out2)

        return out8, out7, out6, out5, out4, out3, out2, out1


class Segmentation(nn.Module):
    def __init__(self, n_mask_classes, n_base_filters):
        super(Segmentation, self).__init__()
        self.seg_level3 = nn.Conv3d(4 * n_base_filters, n_mask_classes, kernel_size=1, bias=False)
        self.seg_level2 = nn.Conv3d(2 * n_base_filters, n_mask_classes, kernel_size=1, bias=False)
        self.seg_level1 = nn.Conv3d(1 * n_base_filters, n_mask_classes, kernel_size=1, bias=False)

    def forward(self, out3, out2, out1):
        seg_out3 = self.seg_level3(out3)
        seg_out2 = self.seg_level2(out2) + F.interpolate(seg_out3, scale_factor=2, mode='nearest')
        seg_out1 = self.seg_level1(out1) + F.interpolate(seg_out2, scale_factor=2, mode='nearest')

        return seg_out1


class Detection(nn.Module):
    def __init__(self, n_loc_classes, loc_anchors, cls_anchors, n_base_filters):
        super(Detection, self).__init__()

        self.n_loc_classes = n_loc_classes

        self.rfb_level3 = RfbBlock3d(12 * n_base_filters, 8 * n_base_filters)
        self.rfb_level4 = RfbBlock3d(12 * n_base_filters, 8 * n_base_filters)

        self.num_anchors = loc_anchors + cls_anchors
        self.loc_heads = nn.ModuleList()

        loc_head = nn.Sequential(nn.Conv3d(8 * n_base_filters, 4 * n_base_filters,
                                           kernel_size=3, padding=1, bias=False),
                                 nn.LeakyReLU(inplace=True),
                                 nn.Conv3d(4 * n_base_filters, loc_anchors[0] * n_loc_classes,
                                           kernel_size=1, padding=0, bias=False))
        for _ in loc_anchors:
            self.loc_heads += [loc_head]

        cls_head = nn.Sequential(nn.Conv3d(8 * n_base_filters, 4 * n_base_filters,
                                           kernel_size=3, padding=1, bias=False),
                                 nn.LeakyReLU(inplace=True),
                                 nn.Conv3d(4 * n_base_filters, n_loc_classes,
                                           kernel_size=1, padding=0, bias=False))
        for _ in cls_anchors:
            self.loc_heads += [cls_head]

    def forward(self, out8, out7, out6, out5, out4, out3, out2, out1):
        out3_down = F.max_pool3d(out3, kernel_size=2, stride=2)
        out4_up = F.interpolate(out4, scale_factor=2, mode='nearest')

        out3_fusion = self.rfb_level3(torch.cat((out3, out4_up), 1))
        out4_fusion = self.rfb_level4(torch.cat((out3_down, out4), 1))

        loc_outputs = []
        for level, fm in enumerate([out3_fusion, out4_fusion, out5, out6, out7, out8]):
            out = self.loc_heads[level](fm)
            size = out.size()
            out = out.reshape(out.size(0), out.size(1), -1)

            out = out.transpose(1, 2).reshape(
                size[0], size[2], size[3], size[4], self.num_anchors[level], self.n_loc_classes)

            loc_outputs.append(out)

        return loc_outputs


class Net(nn.Module):
    def __init__(self, n_channels=1, use_loc=False, use_mask=False,
                 n_loc_classes=5, loc_anchors=[3, 3], cls_anchors=[1, 1, 1, 1],
                 n_mask_classes=1, n_base_filters=16):
        super(Net, self).__init__()

        self.use_loc = use_loc
        self.use_mask = use_mask

        self.fpn = FPN(n_channels, n_base_filters, self.use_mask)

        if self.use_loc:
            self.detection = Detection(n_loc_classes, loc_anchors, cls_anchors, n_base_filters)

        if self.use_mask:
            self.segmentation = Segmentation(n_mask_classes, n_base_filters)

        init_modules(self.modules())

    def forward(self, x, use_loc=False, use_mask=False):
        loc_outputs = []
        mask_outputs = []

        out8, out7, out6, out5, out4, out3, out2, out1 = self.fpn(x)

        if self.use_loc and use_loc:
            loc_outputs = self.detection(out8, out7, out6, out5, out4, out3, out2, out1)

        if self.use_mask and use_mask:
            mask_output = self.segmentation(out3, out2, out1)
            mask_outputs.append(mask_output)

        return loc_outputs, mask_outputs


def net_test():
    cfg = dict()
    cfg['n_channels'] = 1
    cfg['use_loc'] = True
    cfg['use_mask'] = False
    cfg['crop_size'] = [128, 128, 128]
    # cfg['crop_size'] = [128, 256, 256]
    batch_size = 1

    x = torch.rand(batch_size, cfg['n_channels'], cfg['crop_size'][0], cfg['crop_size'][1], cfg['crop_size'][2])

    model = Net(n_channels=cfg['n_channels'], use_loc=cfg['use_loc'], use_mask=cfg['use_mask'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    x = x.to(device)

    model.eval()
    with torch.no_grad():
        loc_outputs, mask_outputs = model(x, use_loc=cfg['use_loc'], use_mask=cfg['use_mask'])
        if loc_outputs is not None:
            for output in loc_outputs:
                print(output.size())
        if mask_outputs is not None:
            for output in mask_outputs:
                print(output.size())

    torch.save({'state_dict': model.state_dict()}, 'test.ckpt')

    param_total_number = sum([param.nelement() for param in model.parameters()])
    print('params: {}/{:.3f}M'.format(param_total_number, param_total_number * 4 / 1000 / 1000))


if __name__ == '__main__':
    for i in range(1):
        net_test()
