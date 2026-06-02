# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


if __name__ == '__main__':
    import os
    import sys

    sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../../')

from testing.net.component_c import init_modules, extend_mask
from testing.net.component_i import create_conv_block, create_conv_block_k1, create_conv_block_k2, create_conv_block_k3
from testing.net.component_i import RfbBlock3d, RfbeBlock3d
from testing.net.component_i import ResBasicBlock3d, ResBottleneck3d, UpBlock3d


class FPN(nn.Module):
    def __init__(self, n_channels, n_base_filters):
        super(FPN, self).__init__()

        self.down_level1 = nn.Sequential(
            RfbeBlock3d(n_channels, 2 * n_base_filters)
        )

        self.down_level2 = nn.Sequential(
            ResBasicBlock3d(2 * n_base_filters, 2 * n_base_filters, stride=(1, 2, 2)),
            ResBasicBlock3d(2 * n_base_filters, 2 * n_base_filters)
        )

        self.down_level3 = nn.Sequential(
            ResBasicBlock3d(2 * n_base_filters, 4 * n_base_filters, stride=(1, 2, 2)),
            ResBasicBlock3d(4 * n_base_filters, 4 * n_base_filters)
        )

        self.down_level4 = nn.Sequential(
            ResBasicBlock3d(4 * n_base_filters, 8 * n_base_filters, stride=2, se=True),
            ResBasicBlock3d(8 * n_base_filters, 8 * n_base_filters, se=True)
        )

        self.down_level5 = nn.Sequential(
            ResBasicBlock3d(8 * n_base_filters, 16 * n_base_filters, stride=2, se=True),
            ResBasicBlock3d(16 * n_base_filters, 16 * n_base_filters, se=True)
        )

        self.down_level6 = nn.Sequential(
            ResBasicBlock3d(16 * n_base_filters, 16 * n_base_filters, stride=2, se=True),
            ResBasicBlock3d(16 * n_base_filters, 16 * n_base_filters, se=True)
        )

        self.down_level7 = nn.Sequential(
            ResBasicBlock3d(16 * n_base_filters, 16 * n_base_filters, stride=2, se=True),
            ResBasicBlock3d(16 * n_base_filters, 16 * n_base_filters, se=True)
        )

        self.up_level6 = UpBlock3d(16 * n_base_filters, 16 * n_base_filters, 16 * n_base_filters)
        self.up_level5 = UpBlock3d(16 * n_base_filters, 16 * n_base_filters, 16 * n_base_filters)
        self.up_level4 = UpBlock3d(16 * n_base_filters, 8 * n_base_filters, 8 * n_base_filters)
        self.up_level3 = UpBlock3d(8 * n_base_filters, 4 * n_base_filters, 4 * n_base_filters)
        self.up_level2 = UpBlock3d(4 * n_base_filters, 2 * n_base_filters, 2 * n_base_filters,
                                   scale_factor=(1, 2, 2))
        self.up_level1 = UpBlock3d(2 * n_base_filters, 2 * n_base_filters, 2 * n_base_filters,
                                   scale_factor=(1, 2, 2))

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

        out7 = down_out7
        out6 = self.up_level6(out7, down_out6)
        out5 = self.up_level5(out6, down_out5)
        out4 = self.up_level4(out5, down_out4)
        out3 = self.up_level3(out4, down_out3)
        out2 = self.up_level2(out3, down_out2)
        out1 = self.up_level1(out2, down_out1)

        out3 = out3 + self.rfb_level3(down_out3)
        out2 = out2 + self.rfb_level2(down_out2)

        return out7, out6, out5, out4, out3, out2, out1


class Segmentation(nn.Module):
    def __init__(self, n_mask_classes, n_base_filters):
        super(Segmentation, self).__init__()
        self.seg_level3 = nn.Conv3d(4 * n_base_filters, n_mask_classes, kernel_size=1, bias=False)
        self.seg_level2 = nn.Conv3d(2 * n_base_filters, n_mask_classes, kernel_size=1, bias=False)
        self.seg_level1 = nn.Conv3d(2 * n_base_filters, n_mask_classes, kernel_size=1, bias=False)

    def forward(self, out3, out2, out1):
        seg_out3 = self.seg_level3(out3)
        seg_out2 = self.seg_level2(out2) + F.interpolate(seg_out3, scale_factor=(1, 2, 2), mode='nearest')
        seg_out1 = self.seg_level1(out1) + F.interpolate(seg_out2, scale_factor=(1, 2, 2), mode='nearest')

        return seg_out1


class Net(nn.Module):
    def __init__(self, n_channels=1, use_loc=False, use_mask=False,
                 n_loc_classes=5, loc_anchors=[3, 3], cls_anchors=[1, 1, 1, 1],
                 n_mask_classes=1, n_base_filters=8):
        super(Net, self).__init__()

        self.use_loc = use_loc
        self.use_mask = use_mask

        self.fpn1 = FPN(n_channels, n_base_filters)
        self.segmentation1 = Segmentation(n_mask_classes, n_base_filters)

        self.fpn2 = FPN(n_channels + n_mask_classes, n_base_filters)
        self.segmentation2 = Segmentation(n_mask_classes, n_base_filters)

        init_modules(self.modules())

    def forward(self, x, use_loc=False, use_mask=False, prev_mask=None, prob_thred=0.5):
        loc_outputs = []
        mask_outputs = []
        if prev_mask is None or torch.sum(prev_mask == 1).item() == 0:
            out7, out6, out5, out4, out3, out2, out1 = self.fpn1(x)
            mask_output_1 = self.segmentation1(out3, out2, out1)
            mask_outputs.append(mask_output_1)

            probability = mask_output_1.sigmoid()
            prev_mask = probability > prob_thred

        mask = extend_mask(prev_mask)
        add_in_data = x[:, 0, :, :, :].view((x.size(0), 1, x.size(2), x.size(3), x.size(4))).clone()
        add_in_data[mask == 0] = -1

        data = torch.cat((x, add_in_data), 1)
        out7, out6, out5, out4, out3, out2, out1 = self.fpn2(data)
        mask_output_2 = self.segmentation2(out3, out2, out1)
        mask_outputs.append(mask_output_2)

        return loc_outputs, mask_outputs


def net_test():
    cfg = dict()
    cfg['n_channels'] = 1
    cfg['use_loc'] = False
    cfg['use_mask'] = True
    cfg['training_crop_size'] = [48, 256, 256]
    # cfg['training_crop_size'] = [64, 320, 320]
    batch_size = 1

    x = torch.rand(batch_size, cfg['n_channels'],
                   cfg['training_crop_size'][0], cfg['training_crop_size'][1], cfg['training_crop_size'][2])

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
