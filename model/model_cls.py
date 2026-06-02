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
        model = Net(n_channels=cfg.get('n_channels'), n_diff_classes=cfg.get('n_diff_classes'),
                    n_mask_classes=cfg.get('n_mask_classes'), use_mask=cfg.get('use_mask'))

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

    def get_device(self):
        return self.device

    def normalize(self, data):
        new_data = self.normalize(data)
        return new_data

    def predict(self, dat1, dat2, dat3, dat4, use_mask=False):
        with torch.no_grad():
            try:
                diff_output, mask_output = self.original_model(dat1, dat2, dat3, dat4, use_mask)
            except RuntimeError as e:
                if "out of memory" in str(e):
                    traceback.print_exc()
                    torch.cuda.empty_cache()
                    time.sleep(1)
                    diff_output, mask_output = self.original_model(dat1, dat2, dat3, dat4, use_mask)
                else:
                    raise e

        return diff_output, mask_output
