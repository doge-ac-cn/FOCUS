# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


if __name__ == '__main__':
    import os
    import sys

    sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../../')

from testing.net.component_c import init_modules, get_data
from testing.net.component_i import create_conv_block, create_conv_block_k1, create_conv_block_k2, create_conv_block_k3
from testing.net.component_i import RfbBlock3d, RfbeBlock3d, RfbfBlock3d
from testing.net.component_i import ResBasicBlock3d, ResBottleneck3d, UpBlock3d


class FPN(nn.Module):
    def __init__(self, n_channels, n_base_filters, groups=1, use_mask=False):
        super(FPN, self).__init__()

        self.use_mask = use_mask

        self.down_level1 = nn.Sequential(
            RfbfBlock3d(n_channels, 1 * n_base_filters, groups=groups)
        )

        self.down_level2 = nn.Sequential(
            ResBasicBlock3d(1 * n_base_filters, 2 * n_base_filters, stride=(1, 2, 2), groups=groups),
            ResBasicBlock3d(2 * n_base_filters, 2 * n_base_filters, groups=groups)
        )

        self.down_level3 = nn.Sequential(
            ResBasicBlock3d(2 * n_base_filters, 4 * n_base_filters, stride=(1, 2, 2), groups=groups),
            ResBasicBlock3d(4 * n_base_filters, 4 * n_base_filters, groups=groups)
        )

        self.down_level4 = nn.Sequential(
            ResBasicBlock3d(4 * n_base_filters, 8 * n_base_filters, stride=2, groups=groups, se=True),
            ResBasicBlock3d(8 * n_base_filters, 8 * n_base_filters, groups=groups, se=True),
            ResBasicBlock3d(8 * n_base_filters, 8 * n_base_filters, groups=groups, se=True)
        )

        self.down_level5 = nn.Sequential(
            ResBasicBlock3d(8 * n_base_filters, 16 * n_base_filters, stride=2, groups=groups, se=True),
            ResBasicBlock3d(16 * n_base_filters, 8 * n_base_filters, groups=groups, se=True),
            ResBasicBlock3d(8 * n_base_filters, 16 * n_base_filters, groups=groups, se=True)
        )

        self.down_level6 = nn.Sequential(
            ResBasicBlock3d(16 * n_base_filters, 16 * n_base_filters, stride=2, groups=groups, se=True)
        )

        self.down_level7 = nn.Sequential(
            ResBasicBlock3d(16 * n_base_filters, 16 * n_base_filters, stride=2, groups=groups, se=True)
        )

        self.down_level8 = nn.Sequential(
            create_conv_block_k3(16 * n_base_filters, 16 * n_base_filters, padding=0, bn=False)
        )

        if self.use_mask:
            self.up_level4 = UpBlock3d(16 * n_base_filters, 8 * n_base_filters, 8 * n_base_filters, groups=groups)
            self.up_level3 = UpBlock3d(8 * n_base_filters, 4 * n_base_filters, 4 * n_base_filters, groups=groups)
            self.up_level2 = UpBlock3d(4 * n_base_filters, 2 * n_base_filters, 2 * n_base_filters, groups=groups,
                                       scale_factor=(1, 2, 2))
            self.up_level1 = UpBlock3d(2 * n_base_filters, 1 * n_base_filters, 1 * n_base_filters, groups=groups,
                                       scale_factor=(1, 2, 2))

            self.rfb_level3 = RfbBlock3d(4 * n_base_filters, 4 * n_base_filters, groups=groups)
            self.rfb_level2 = RfbBlock3d(2 * n_base_filters, 2 * n_base_filters, groups=groups)

    def forward(self, x, use_mask=False):
        down_out1 = self.down_level1(x)
        down_out2 = self.down_level2(down_out1)
        down_out3 = self.down_level3(down_out2)
        down_out4 = self.down_level4(down_out3)
        down_out5 = self.down_level5(down_out4)
        down_out6 = self.down_level6(down_out5)
        down_out7 = self.down_level7(down_out6)
        down_out8 = self.down_level8(down_out7)

        out8 = down_out8
        out7 = down_out7
        out6 = down_out6
        out5 = down_out5
        if self.use_mask and use_mask:
            out4 = self.up_level4(out5, down_out4)
            out3 = self.up_level3(out4, down_out3)
            out2 = self.up_level2(out3, down_out2)
            out1 = self.up_level1(out2, down_out1)

            out3 = out3 + self.rfb_level3(down_out3)
            out2 = out2 + self.rfb_level2(down_out2)
        else:
            out4, out3, out2, out1 = None, None, None, None

        return out8, out7, out6, out5, out4, out3, out2, out1


class Segmentation(nn.Module):
    def __init__(self, n_mask_classes, n_base_filters, groups=1):
        super(Segmentation, self).__init__()
        self.seg_level3 = nn.Conv3d(4 * n_base_filters, n_mask_classes, kernel_size=1, groups=groups, bias=False)
        self.seg_level2 = nn.Conv3d(2 * n_base_filters, n_mask_classes, kernel_size=1, groups=groups, bias=False)
        self.seg_level1 = nn.Conv3d(1 * n_base_filters, n_mask_classes, kernel_size=1, groups=groups, bias=False)

    def forward(self, out3, out2, out1):
        seg_out3 = self.seg_level3(out3)
        seg_out2 = self.seg_level2(out2) + F.interpolate(seg_out3, scale_factor=(1, 2, 2), mode='nearest')
        seg_out1 = self.seg_level1(out1) + F.interpolate(seg_out2, scale_factor=(1, 2, 2), mode='nearest')

        return seg_out1


class Net(nn.Module):
    def __init__(self, n_channels=1, n_diff_classes=1, n_mask_classes=1, n_base_filters=8, use_mask=False):
        super(Net, self).__init__()

        self.use_mask = use_mask

        self.fpn = FPN(8 * n_channels, n_base_filters, use_mask=self.use_mask)

        if self.use_mask:
            self.segmentation = Segmentation(n_mask_classes, n_base_filters)

        self.diff_classifier = nn.Linear(16 * n_base_filters, n_diff_classes)

        init_modules(self.modules())

    def run(self, data, use_mask=False):
        out8, out7, out6, out5, out4, out3, out2, out1 = self.fpn(data, use_mask)

        out8_avg = F.adaptive_avg_pool3d(out8, (1, 1, 1))
        out = torch.flatten(out8_avg, 1)
        diff_output = self.diff_classifier(out)

        mask_output = diff_output
        if self.use_mask and use_mask:
            mask_output = self.segmentation(out3, out2, out1)

        return diff_output, mask_output

    def forward(self, dat1, dat2, dat3, dat4, use_mask=False):
        data = dat3 if self.use_mask else dat4

        return self.run(data, use_mask)


def net_test():
    cfg = dict()
    cfg['n_channels'] = 1
    cfg['n_diff_classes'] = 1
    cfg['n_mask_classes'] = 1
    cfg['training_crop_size'] = [48, 256, 256]
    batch_size = 1

    x = torch.rand(batch_size, cfg['n_channels'],
                   cfg['training_crop_size'][0], cfg['training_crop_size'][1], cfg['training_crop_size'][2])
    mask = torch.zeros(x.size())
    mask[:, :, 10:20, 10:20, 10:20] = 1
    dat1, dat2, dat3, dat4 = get_data(x, mask)

    model = Net(n_channels=cfg.get('n_channels'), n_diff_classes=cfg.get('n_diff_classes'),
                n_mask_classes=cfg.get('n_mask_classes'))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    dat1 = dat1.to(device)
    dat2 = dat2.to(device)
    dat3 = dat3.to(device)
    dat4 = dat4.to(device)

    model.eval()
    with torch.no_grad():
        diff_output, mask_output = model(dat1, dat2, dat3, dat4, use_mask=True)
        if diff_output is not None:
            print(diff_output.size())
        if mask_output is not None:
            print(mask_output.size())

    torch.save({'state_dict': model.state_dict()}, 'test.ckpt')

    param_total_number = sum([param.nelement() for param in model.parameters()])
    print('params: {}/{:.3f}M'.format(param_total_number, param_total_number * 4 / 1000 / 1000))


if __name__ == '__main__':
    for i in range(1):
        net_test()
