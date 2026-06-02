# -*- coding: utf-8 -*-
import time
import numpy as np
import traceback

import torch
from torch.nn import DataParallel

from testing.net.normalize import Normalize


class Model(object):
    def __init__(self, Net, cfg, model_path, GPU):
        super(Model, self).__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = Net(n_channels=cfg.get('n_channels'),
                    use_loc=cfg['use_loc'],
                    use_mask=cfg['use_mask'],
                    n_loc_classes=cfg.get('n_loc_classes'),
                    loc_anchors=cfg.get('loc_anchors'),
                    cls_anchors=cfg.get('cls_anchors'))

        if torch.cuda.is_available():
            model_param = torch.load(model_path)
        else:
            model_param = torch.load(model_path, map_location=lambda storage, loc: storage)
        model.load_state_dict(model_param['state_dict'])
        model = model.to(self.device)
        gpus = len(GPU.split(','))
        if torch.cuda.is_available() and gpus > 1:
            device_ids = list(range(gpus))
            model = DataParallel(model, device_ids=device_ids)
        self.original_model = model
        self.original_model.eval()
        self.cfg = cfg

        normalize = Normalize()
        self.normalize = normalize.to(self.device)

    def get_model_cfg(self):
        return self.cfg

    def predict(self, data, use_loc=False, use_mask=False):
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data.astype(np.float32))

        data = data.to(self.device)
        data = self.normalize(data)

        with torch.no_grad():
            try:
                loc_outputs, mask_output = self.original_model(data, use_loc, use_mask)
            except RuntimeError as e:
                if "out of memory" in str(e):
                    traceback.print_exc()
                    torch.cuda.empty_cache()
                    time.sleep(1)
                    loc_outputs, mask_output = self.original_model(data, use_loc, use_mask)
                else:
                    raise e

        return loc_outputs, mask_output

    def get_anchor_coords(self, target_size, stride):
        """
        获取anchor在z, y, x轴上的中心点坐标
        """
        offset = 0.5
        z_center_anchors = torch.arange(offset, offset + target_size[0]) * stride[0]
        y_center_anchors = torch.arange(offset, offset + target_size[1]) * stride[1]
        x_center_anchors = torch.arange(offset, offset + target_size[2]) * stride[2]

        return z_center_anchors.to(self.device), y_center_anchors.to(self.device), x_center_anchors.to(self.device)

    def transform_loc_output(self, loc_output, stride, anchor_sizes, variances, crop_coords):
        anchor_sizes = torch.FloatTensor(anchor_sizes).to(self.device)
        crop_coords = torch.FloatTensor(crop_coords).to(self.device)

        # 获取anchor在z, y, x轴上的中心点坐标
        z_center_anchors, y_center_anchors, x_center_anchors = self.get_anchor_coords(loc_output.shape[1:4], stride)

        loc_output[:, :, :, :, :, 0] = torch.sigmoid(loc_output[:, :, :, :, :, 0])
        loc_output[:, :, :, :, :, 1] = crop_coords[:, 0].reshape((-1, 1, 1, 1, 1)) + \
                                       z_center_anchors.reshape((-1, 1, 1, 1)) + \
                                       loc_output[:, :, :, :, :, 1] * variances[0] * anchor_sizes
        loc_output[:, :, :, :, :, 2] = crop_coords[:, 1].reshape((-1, 1, 1, 1, 1)) + \
                                       y_center_anchors.reshape((1, -1, 1, 1)) + \
                                       loc_output[:, :, :, :, :, 2] * variances[1] * anchor_sizes
        loc_output[:, :, :, :, :, 3] = crop_coords[:, 2].reshape((-1, 1, 1, 1, 1)) + \
                                       x_center_anchors.reshape((1, 1, -1, 1)) + \
                                       loc_output[:, :, :, :, :, 3] * variances[2] * anchor_sizes
        loc_output[:, :, :, :, :, 4] = torch.exp(loc_output[:, :, :, :, :, 4] * variances[3]) * anchor_sizes

        return loc_output
