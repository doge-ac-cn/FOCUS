import torch
import torch.nn as nn
import torch.nn.functional as F


def create_conv_block(in_planes, out_planes, kernel_size=1, stride=1, padding=0,
                      dilation=1, groups=1, bias=False, bn=True, activation=True):
    layers = []
    layers.append(nn.Conv3d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding,
                            dilation=dilation, groups=groups, bias=bias))
    if bn:
        layers.append(nn.InstanceNorm3d(out_planes))
    if activation:
        layers.append(nn.LeakyReLU(inplace=True))
    return nn.Sequential(*layers)


def create_conv_block_k1(in_planes, out_planes, kernel_size=1, stride=1, padding=0,
                         dilation=1, groups=1, bias=False, bn=True, activation=True):
    return create_conv_block(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding,
                             dilation=dilation, groups=groups, bias=bias, bn=bn, activation=activation)


def create_conv_block_k3(in_planes, out_planes, kernel_size=3, stride=1, padding=1,
                         dilation=1, groups=1, bias=False, bn=True, activation=True):
    return create_conv_block(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding,
                             dilation=dilation, groups=groups, bias=bias, bn=bn, activation=activation)


class RfbBlock3d(nn.Module):

    def __init__(self, in_planes, out_planes, stride=1, visual=1):
        super(RfbBlock3d, self).__init__()

        inter_planes = max(in_planes // 8, 1)

        self.branch1 = nn.Sequential(
            create_conv_block_k1(in_planes, 2*inter_planes, stride=stride),
            create_conv_block_k3(2*inter_planes, 2*inter_planes,
                                 padding=1, dilation=1, activation=False)
        )
        self.branch2 = nn.Sequential(
            create_conv_block_k1(in_planes, inter_planes),
            create_conv_block_k3(inter_planes, 2*inter_planes, stride=stride),
            create_conv_block_k3(2*inter_planes, 2*inter_planes,
                                 padding=visual+1, dilation=visual+1, activation=False)
        )
        self.branch3 = nn.Sequential(
            create_conv_block_k1(in_planes, inter_planes),
            create_conv_block(inter_planes, 2*inter_planes, kernel_size=5, stride=stride, padding=2),
            create_conv_block_k3(2*inter_planes, 2*inter_planes,
                                 padding=2*visual+1, dilation=2*visual+1, activation=False)
        )

        self.concat_conv = create_conv_block_k1(6*inter_planes, out_planes, activation=False)
        self.shortcut = create_conv_block_k1(in_planes, out_planes, stride=stride, activation=False)

        self.relu = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)

        out = self.concat_conv(torch.cat((x1, x2, x3), 1))

        out = out + self.shortcut(x)
        out = self.relu(out)

        return out


class RfbsBlock3d(nn.Module):

    def __init__(self, in_planes, out_planes, stride=1, visual=1):
        super(RfbsBlock3d, self).__init__()

        inter_planes = max(in_planes // 8, 1)

        self.branch1 = nn.Sequential(
            create_conv_block_k1(in_planes, 2*inter_planes, stride=stride),
            create_conv_block_k3(2*inter_planes, 2*inter_planes,
                                 padding=1, dilation=1, activation=False)
        )
        self.branch2 = nn.Sequential(
            create_conv_block_k1(in_planes, inter_planes),
            create_conv_block_k3(inter_planes, 2*inter_planes, stride=stride),
            create_conv_block_k3(2*inter_planes, 2*inter_planes,
                                 padding=visual+1, dilation=visual+1, activation=False)
        )
        self.branch3 = nn.Sequential(
            create_conv_block_k1(in_planes, inter_planes),
            create_conv_block(inter_planes, 2*inter_planes, kernel_size=5, stride=stride, padding=2),
            create_conv_block_k3(2*inter_planes, 2*inter_planes,
                                 padding=2*visual+1, dilation=2*visual+1, activation=False)
        )
        self.branch4 = nn.Sequential(
            create_conv_block_k1(in_planes, inter_planes),
            create_conv_block(inter_planes, 2*inter_planes, kernel_size=7, stride=stride, padding=3),
            create_conv_block_k3(2*inter_planes, 2*inter_planes,
                                 padding=2*visual+1, dilation=2*visual+1, activation=False)
        )

        self.concat_conv = create_conv_block_k1(8*inter_planes, out_planes, activation=False)
        self.shortcut = create_conv_block_k1(in_planes, out_planes, stride=stride, activation=False)

        self.relu = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x4 = self.branch4(x)

        out = self.concat_conv(torch.cat((x1, x2, x3, x4), 1))

        out = out + self.shortcut(x)
        out = self.relu(out)

        return out


class DownBlock(nn.Module):
    def __init__(self, in_planes, out_planes, stride=1):
        super(DownBlock, self).__init__()

        self.conv1 = create_conv_block_k3(in_planes, out_planes, stride=stride)

        self.conv2 = create_conv_block_k1(out_planes, out_planes)

        self.conv3 = create_conv_block_k3(out_planes, out_planes, activation=False)

        self.relu = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        out = self.conv1(x)
        residual = out

        out = self.conv2(out)
        out = self.conv3(out)

        out = out + residual
        out = self.relu(out)
        return out


class UpBlock(nn.Module):
    def __init__(self, in_planes, out_planes):
        super(UpBlock, self).__init__()

        self.conv1 = create_conv_block_k3(in_planes, out_planes)

        self.conv2 = create_conv_block_k1(out_planes, out_planes)

        self.conv3 = create_conv_block_k3(out_planes, out_planes, activation=False)

        self.relu = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        out = F.interpolate(x, scale_factor=2, mode='nearest')
        out = self.conv1(out)
        residual = out

        out = self.conv2(out)
        out = self.conv3(out)

        out = out + residual
        out = self.relu(out)
        return out


class DilationBlock(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
        super(DilationBlock, self).__init__()

        self.conv1 = create_conv_block_k3(in_planes, out_planes, kernel_size=kernel_size,
                                          stride=stride, padding=padding, dilation=dilation)

        self.conv2 = create_conv_block_k1(out_planes, out_planes, dilation=dilation)

        self.conv3 = create_conv_block_k3(out_planes, out_planes, kernel_size=kernel_size,
                                          stride=stride, padding=padding, dilation=dilation, activation=False)

        self.relu = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        out = self.conv1(x)
        residual = out

        out = self.conv2(out)
        out = self.conv3(out)

        out = out + residual
        out = self.relu(out)
        return out


class LocalizationBlock(nn.Module):
    def __init__(self, in_planes, out_planes, stride=1):
        super(LocalizationBlock, self).__init__()

        self.conv1 = create_conv_block_k3(in_planes, out_planes, stride=stride)

        self.conv2 = create_conv_block_k1(out_planes, out_planes)

    def forward(self, x):
        out = self.conv1(x)

        out = self.conv2(out)
        return out


class FPN(nn.Module):
    def __init__(self, n_channels, n_base_filters):
        super(FPN, self).__init__()

        self.n_channels = n_channels

        self.down_level1 = DownBlock(self.n_channels,     1 * n_base_filters, stride=1)
        self.down_level2 = DownBlock(1 * n_base_filters,  2 * n_base_filters, stride=2)
        self.down_level3 = DownBlock(2 * n_base_filters,  4 * n_base_filters, stride=2)
        self.down_level4 = DownBlock(4 * n_base_filters,  8 * n_base_filters, stride=2)
        self.down_level5 = DownBlock(8 * n_base_filters,  8 * n_base_filters, stride=2)

        self.up_level4   = UpBlock(  8 * n_base_filters,  8 * n_base_filters)
        self.up_level3   = UpBlock(  8 * n_base_filters,  4 * n_base_filters)
        self.up_level2   = UpBlock(  4 * n_base_filters,  2 * n_base_filters)
        self.up_level1   = UpBlock(  2 * n_base_filters,  1 * n_base_filters)

        self.loc_level4  = LocalizationBlock(16 * n_base_filters, 8 * n_base_filters)
        self.loc_level3  = LocalizationBlock( 8 * n_base_filters, 4 * n_base_filters)
        self.loc_level2  = LocalizationBlock( 4 * n_base_filters, 2 * n_base_filters)
        self.loc_level1  = LocalizationBlock( 2 * n_base_filters, 1 * n_base_filters)

        self.dilation_level2_1 = DilationBlock(2 * n_base_filters, 2 * n_base_filters,
                                               padding=2, dilation=2)
        self.dilation_level2_2 = DilationBlock(2 * n_base_filters, 4 * n_base_filters,
                                               padding=4, dilation=4)
        self.dilation_level2_3 = DilationBlock(4 * n_base_filters, 4 * n_base_filters,
                                               padding=8, dilation=8)
        self.dilation_level2_4 = DilationBlock(4 * n_base_filters, 4 * n_base_filters,
                                               padding=4, dilation=4)
        self.dilation_level2_5 = DilationBlock(4 * n_base_filters, 2 * n_base_filters,
                                               padding=2, dilation=2)
        self.dilation_loc_level3 = LocalizationBlock(8 * n_base_filters, 4 * n_base_filters, stride=2)
        self.dilation_loc_level2 = LocalizationBlock(4 * n_base_filters, 2 * n_base_filters)

    def forward(self, x):
        down_out1 = self.down_level1(x)
        down_out2 = self.down_level2(down_out1)
        down_out3 = self.down_level3(down_out2)
        down_out4 = self.down_level4(down_out3)
        down_out5 = self.down_level5(down_out4)

        dilation_out2_1 = self.dilation_level2_1(down_out2)
        dilation_out2_2 = self.dilation_level2_2(dilation_out2_1)
        dilation_out2_3 = self.dilation_level2_3(dilation_out2_2)
        dilation_out2_4 = self.dilation_level2_4(dilation_out2_3)
        dilation_out2_5 = self.dilation_level2_5(dilation_out2_4)

        dilation_loc_out3 = self.dilation_loc_level3(torch.cat((dilation_out2_2, dilation_out2_4), 1))
        dilation_loc_out2 = self.dilation_loc_level2(torch.cat((dilation_out2_1, dilation_out2_5), 1))

        out5    = down_out5
        up_out4 = self.up_level4(out5)
        out4    = self.loc_level4(torch.cat((down_out4, up_out4), 1))
        up_out3 = self.up_level3(out4)
        out3    = self.loc_level3(torch.cat((down_out3, up_out3), 1)) + dilation_loc_out3
        up_out2 = self.up_level2(out3)
        out2    = self.loc_level2(torch.cat((down_out2, up_out2), 1)) + dilation_loc_out2
        up_out1 = self.up_level1(out2)
        out1    = self.loc_level1(torch.cat((down_out1, up_out1), 1))

        return out5, out4, out3, out2, out1


class Segmentation(nn.Module):
    def __init__(self, n_mask_classes, n_base_filters):
        super(Segmentation, self).__init__()

        self.n_mask_classes = n_mask_classes

        self.seg_level3 = nn.Conv3d(4 * n_base_filters, self.n_mask_classes, kernel_size=1, bias=False)
        self.seg_level2 = nn.Conv3d(2 * n_base_filters, self.n_mask_classes, kernel_size=1, bias=False)
        self.seg_level1 = nn.Conv3d(1 * n_base_filters, self.n_mask_classes, kernel_size=1, bias=False)

    def forward(self, out3, out2, out1):
        seg_out3 = self.seg_level3(out3)
        seg_out2 = self.seg_level2(out2) + F.interpolate(seg_out3, scale_factor=2, mode='nearest')
        seg_out1 = self.seg_level1(out1) + F.interpolate(seg_out2, scale_factor=2, mode='nearest')

        return seg_out1


class Detection(nn.Module):
    def __init__(self, n_loc_classes, loc_anchors, cls_anchors, n_base_filters):
        super(Detection, self).__init__()

        self.n_loc_classes = n_loc_classes

        self.rfb3 = RfbsBlock3d(12 * n_base_filters, 8 * n_base_filters)
        self.rfb4 = RfbBlock3d( 12 * n_base_filters, 8 * n_base_filters)

        self.num_anchors = loc_anchors + cls_anchors
        self.loc_heads = nn.ModuleList()

        loc_head = nn.Sequential(nn.Conv3d(8 * n_base_filters, 2 * n_base_filters,
                                           kernel_size=3, padding=1, bias=False),
                                 nn.LeakyReLU(inplace=True),
                                 nn.Conv3d(2 * n_base_filters, loc_anchors[0] * self.n_loc_classes,
                                           kernel_size=1, padding=0, bias=False))
        for _ in loc_anchors:
            self.loc_heads += [loc_head]

        cls_head = nn.Sequential(nn.Conv3d(8 * n_base_filters, 2 * n_base_filters,
                                           kernel_size=3, padding=1, bias=False),
                                 nn.LeakyReLU(inplace=True),
                                 nn.Conv3d(2 * n_base_filters, self.n_loc_classes,
                                           kernel_size=1, padding=0, bias=False))
        for _ in cls_anchors:
            self.loc_heads += [cls_head]

        self.dropout = nn.Dropout3d(p=0.3, inplace=False)

    def forward(self, out5, out4, out3):
        out3_down = F.max_pool3d(out3, kernel_size=2, stride=2)
        out4_up = F.interpolate(out4, scale_factor=2, mode='nearest')

        out3_fusion = self.rfb3(torch.cat((out3, out4_up), 1))
        out4_fusion = self.rfb4(torch.cat((out3_down, out4), 1))

        loc_outputs = []
        for i, fm in enumerate([out3_fusion, out4_fusion]):
            out = self.loc_heads[i](self.dropout(fm))
            size = out.size()
            out = out.reshape(out.size(0), out.size(1), -1)

            out = out.transpose(1, 2).reshape(
                size[0], size[2], size[3], size[4], self.num_anchors[i], self.n_loc_classes)

            loc_outputs.append(out)

        return loc_outputs


class Net(nn.Module):
    def __init__(self, n_channels=1, use_loc=False, use_mask=False,
                 n_loc_classes=5, loc_anchors=[3, 3], cls_anchors=[1, 1, 1, 1],
                 n_mask_classes=1, n_base_filters=16):
        super(Net, self).__init__()

        self.fpn = FPN(n_channels, n_base_filters)

        # self.detection = Detection(n_loc_classes, loc_anchors, cls_anchors, n_base_filters)

        self.segmentation = Segmentation(n_mask_classes, n_base_filters)

    def forward(self, x, use_loc=False, use_mask=False, prev_mask=None, prob_thred=0.5):
        out5, out4, out3, out2, out1 = self.fpn(x)

        loc_outputs = None
        mask_outputs = []
        # if use_loc:
        #     loc_outputs = self.detection(out5, out4, out3)

        if use_mask:
            mask_output = self.segmentation(out3, out2, out1)
            mask_outputs.append(mask_output)

        return loc_outputs, mask_outputs


def test():
    n_channels = 1
    use_loc = True
    use_mask = True

    import time
    start_time = time.time()

    data = torch.rand(1, n_channels, 96, 128, 128)

    print('Data Gen Run Time: {:.2f}'.format(time.time() - start_time))
    start_time = time.time()

    model = Net(n_channels)

    print('Net Gen Run Time: {:.2f}'.format(time.time() - start_time))
    start_time = time.time()

    loc_outputs, mask_outputs = model(data, use_loc=use_loc, use_mask=use_mask)
    print('Net Run Time: {:.2f}'.format(time.time() - start_time))

    if loc_outputs is not None:
        for output in loc_outputs:
            print(output.size())

    if mask_outputs is not None:
        for output in mask_outputs:
            print(output.size())

    torch.save({'state_dict': model.state_dict()}, 'test.ckpt')


if __name__ == '__main__':
    test()
