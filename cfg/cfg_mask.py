# -*- coding: utf-8 -*-

cfg_solid_mask_1024u = dict()
cfg_solid_mask_1024u['task'] = 'mask'
cfg_solid_mask_1024u['model'] = '1024u'
cfg_solid_mask_1024u['n_channels'] = 1
cfg_solid_mask_1024u['use_loc'] = False
cfg_solid_mask_1024u['use_mask'] = True
cfg_solid_mask_1024u['predict_crop_size'] = [64, 256, 256]
cfg_solid_mask_1024u['predict_big_crop_size'] = [64, 320, 320]


cfg_subsolid_mask_1024u = dict()
cfg_subsolid_mask_1024u['task'] = 'mask'
cfg_subsolid_mask_1024u['model'] = '1024u'
cfg_subsolid_mask_1024u['n_channels'] = 1
cfg_subsolid_mask_1024u['use_loc'] = False
cfg_subsolid_mask_1024u['use_mask'] = True
cfg_subsolid_mask_1024u['predict_crop_size'] = [64, 256, 256]
cfg_subsolid_mask_1024u['predict_big_crop_size'] = [64, 320, 320]


cfg_mask_1024 = dict()


cfg_mask_512 = dict()


old_cfg_mask_512 = dict()
old_cfg_mask_512['task'] = 'mask'
old_cfg_mask_512['model'] = '512'
old_cfg_mask_512['n_channels'] = 4
old_cfg_mask_512['use_loc'] = False
old_cfg_mask_512['use_mask'] = True
old_cfg_mask_512['predict_crop_size'] = [96, 128, 128]
old_cfg_mask_512['predict_big_crop_size'] = [96, 192, 192]
