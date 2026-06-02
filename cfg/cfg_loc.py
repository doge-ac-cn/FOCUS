# -*- coding: utf-8 -*-

cfg_loc_512 = dict()
cfg_loc_512['task'] = 'loc'
cfg_loc_512['model'] = '512'
cfg_loc_512['n_channels'] = 1
cfg_loc_512['use_loc'] = True
cfg_loc_512['use_mask'] = False
cfg_loc_512['n_loc_classes'] = 5
cfg_loc_512['loc_strides'] = [(4, 4, 4), (8, 8, 8), (16, 16, 16), (32, 32, 32), (64, 64, 64), (128, 128, 128)]
cfg_loc_512['anchor_sizes'] = [[5, 15, 25], [20, 40, 60], [-1], [-1], [-1], [-1]]
cfg_loc_512['variances'] = [0.5, 0.5, 0.5, 1.0]
cfg_loc_512['loc_anchors'] = [3, 3]
cfg_loc_512['cls_anchors'] = [1, 1, 1, 1]
cfg_loc_512['loc_anchor_num'] = 3 * 32 * 32 * 32 + 3 * 16 * 16 * 16
cfg_loc_512['predict_crop_size'] = [128, 128, 128]
cfg_loc_512['predict_big_crop_size'] = [128, 128, 128]
cfg_loc_512['predict_crop_overlap'] = [32, 64, 64]
cfg_loc_512['predict_crop_edge'] = True
cfg_loc_512['prob_thred'] = 0.5
