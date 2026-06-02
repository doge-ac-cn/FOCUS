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

    def predict(self, data, use_loc=False, use_mask=False, prev_mask=None):
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data.astype(np.float32))
        if prev_mask is not None and isinstance(prev_mask, np.ndarray):
            prev_mask = torch.from_numpy(prev_mask.astype(np.float32))

        data = data.to(self.device)
        data = self.normalize(data)
        if prev_mask is not None:
            prev_mask = prev_mask.to(self.device)

        with torch.no_grad():
            try:
                loc_outputs, mask_outputs = self.original_model(data, use_loc, use_mask, prev_mask)
            except RuntimeError as e:
                if "out of memory" in str(e):
                    traceback.print_exc()
                    torch.cuda.empty_cache()
                    time.sleep(1)
                    loc_outputs, mask_outputs = self.original_model(data, use_loc, use_mask, prev_mask)
                else:
                    raise e

        return loc_outputs, mask_outputs
