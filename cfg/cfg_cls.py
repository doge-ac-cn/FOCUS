# -*- coding: utf-8 -*-

cfg_dict = dict()
cfg_dict['average_density'] = '平均密度：'
cfg_dict['average_diameter'] = '平均直径：'
cfg_dict['nodule_diameter'] = '最大直径：'
cfg_dict['nodule_tips'] = '提示：'
cfg_dict['uncertainty'] = '(有不确定因素)'


code_dict1 = dict()
code_dict1['1000'] = '良性'
code_dict1['1001'] = '疑似良性'
code_dict1['1009'] = '疑似良性，钙化可能性大'
code_dict1['1010'] = '疑似良性，炎症可能性大'
# code_dict1['1020'] = '疑似良性，增生可能性大'
code_dict1['1020'] = '疑似良性，其它良可能性大'
code_dict1['1060'] = '疑似良性，霉菌可能性大'
code_dict1['1070'] = '疑似良性，错构瘤可能性大'
code_dict1['1071'] = '疑似良性，脂肪瘤可能性大'
code_dict1['1072'] = '疑似良性，纤维瘤可能性大'
code_dict1['1080'] = '疑似良性，结核可能性大'
code_dict1['1090'] = '疑似良性，隔离症可能性大'
code_dict1['2010'] = '疑似恶性，不典型腺瘤样增生可能性大'
code_dict1['2011'] = '疑似恶性，不典型腺瘤样增生可能性大，原位腺癌不能排除'
code_dict1['2019'] = '疑似恶性，原位腺癌可能性大，不典型腺瘤样增生不能排除'
code_dict1['2020'] = '疑似恶性，原位腺癌可能性大'
code_dict1['2021'] = '疑似恶性，原位腺癌可能性大，微浸润性腺癌不能排除'
code_dict1['2029'] = '疑似恶性，微浸润性腺癌可能性大，原位腺癌不能排除'
code_dict1['2030'] = '疑似恶性，微浸润性腺癌可能性大'
code_dict1['2031'] = '疑似恶性，微浸润性腺癌可能性大，浸润性腺癌不能排除'
code_dict1['2039'] = '疑似恶性，浸润性腺癌可能性大，微浸润性腺癌不能排除'
code_dict1['2040'] = '疑似恶性，浸润性腺癌可能性大'
code_dict1['3001'] = '疑似恶性，鳞癌可能性大'
code_dict1['4001'] = '疑似恶性，腺鳞癌可能性大'
# code_dict1['5001'] = '疑似恶性，小细胞癌可能性大'
code_dict1['5001'] = '疑似恶性，其它恶可能性大'
code_dict1['6001'] = '疑似恶性，大细胞癌可能性大'
code_dict1['9001'] = '疑似恶性'


code_dict = dict()
code_dict['1000'] = '良性'
code_dict['1001'] = '良性的可能性为{}%'
code_dict['1009'] = '良性的可能性为{}%，钙化结节的可能性为{}%'
code_dict['1010'] = '良性的可能性为{}%，炎症的可能性为{}%'
# code_dict['1020'] = '良性的可能性为{}%，增生的可能性为{}%'
code_dict['1020'] = '良性的可能性为{}%，其它良的可能性为{}%'
code_dict['1060'] = '良性的可能性为{}%，霉菌的可能性为{}%'
code_dict['1070'] = '良性的可能性为{}%，错构瘤的可能性为{}%'
code_dict['1071'] = '良性的可能性为{}%，脂肪瘤的可能性为{}%'
code_dict['1072'] = '良性的可能性为{}%，纤维瘤的可能性为{}%'
code_dict['1080'] = '良性的可能性为{}%，结核的可能性为{}%'
code_dict['1090'] = '良性的可能性为{}%，隔离症的可能性为{}%'
code_dict['2010'] = '恶性的可能性为{}%，不典型腺瘤样增生的可能性为{}%'
code_dict['2011'] = '恶性的可能性为{}%，不典型腺瘤样增生的可能性为{}%，原位腺癌不能排除'
code_dict['2019'] = '恶性的可能性为{}%，原位腺癌的可能性为{}%，不典型腺瘤样增生不能排除'
code_dict['2020'] = '恶性的可能性为{}%，原位腺癌的可能性为{}%'
code_dict['2021'] = '恶性的可能性为{}%，原位腺癌的可能性为{}%，微浸润性腺癌不能排除'
code_dict['2029'] = '恶性的可能性为{}%，微浸润性腺癌的可能性为{}%，原位腺癌不能排除'
code_dict['2030'] = '恶性的可能性为{}%，微浸润性腺癌的可能性为{}%'
code_dict['2031'] = '恶性的可能性为{}%，微浸润性腺癌的可能性为{}%，浸润性腺癌不能排除'
code_dict['2039'] = '恶性的可能性为{}%，浸润性腺癌的可能性为{}%，微浸润性腺癌不能排除'
code_dict['2040'] = '恶性的可能性为{}%，浸润性腺癌的可能性为{}%'
code_dict['3001'] = '恶性的可能性为{}%，鳞癌的可能性为{}%'
code_dict['4001'] = '恶性的可能性为{}%，腺鳞癌的可能性为{}%'
# code_dict['5001'] = '恶性的可能性为{}%，小细胞癌的可能性为{}%'
code_dict['5001'] = '恶性的可能性为{}%，其它恶的可能性为{}%'
code_dict['6001'] = '恶性的可能性为{}%，大细胞癌的可能性为{}%'
code_dict['9001'] = '恶性的可能性为{}%'


cfg_cls112_1024u = dict()
cfg_cls112_1024u['task'] = 'cls'
cfg_cls112_1024u['model'] = '1024u'
cfg_cls112_1024u['mode'] = 11
cfg_cls112_1024u['use_mask'] = True
cfg_cls112_1024u['n_channels'] = 1
cfg_cls112_1024u['n_diff_classes'] = 1
cfg_cls112_1024u['n_mask_classes'] = 1
cfg_cls112_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls118_1024u = dict()
cfg_cls118_1024u['task'] = 'cls'
cfg_cls118_1024u['model'] = '1024u'
cfg_cls118_1024u['mode'] = 11
cfg_cls118_1024u['use_mask'] = True
cfg_cls118_1024u['n_channels'] = 1
cfg_cls118_1024u['n_diff_classes'] = 19
cfg_cls118_1024u['n_mask_classes'] = 1
cfg_cls118_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls212_1024u = dict()
cfg_cls212_1024u['task'] = 'cls'
cfg_cls212_1024u['model'] = '1024u'
cfg_cls212_1024u['mode'] = 21
cfg_cls212_1024u['use_mask'] = True
cfg_cls212_1024u['n_channels'] = 1
cfg_cls212_1024u['n_diff_classes'] = 1
cfg_cls212_1024u['n_mask_classes'] = 1
cfg_cls212_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls215_1024u = cfg_cls212_1024u.copy()
cfg_cls215_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls218_1024u = cfg_cls212_1024u.copy()
cfg_cls218_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls222_1024u = dict()
cfg_cls222_1024u['task'] = 'cls'
cfg_cls222_1024u['model'] = '1024u'
cfg_cls222_1024u['mode'] = 22
cfg_cls222_1024u['use_mask'] = True
cfg_cls222_1024u['n_channels'] = 1
cfg_cls222_1024u['n_diff_classes'] = 1
cfg_cls222_1024u['n_mask_classes'] = 1
cfg_cls222_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls225_1024u = cfg_cls222_1024u.copy()
cfg_cls225_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls228_1024u = cfg_cls222_1024u.copy()
cfg_cls228_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls232_1024u = dict()
cfg_cls232_1024u['task'] = 'cls'
cfg_cls232_1024u['model'] = '1024u'
cfg_cls232_1024u['mode'] = 23
cfg_cls232_1024u['use_mask'] = False
cfg_cls232_1024u['n_channels'] = 1
cfg_cls232_1024u['n_diff_classes'] = 1
cfg_cls232_1024u['n_mask_classes'] = 1
cfg_cls232_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls235_1024u = cfg_cls232_1024u.copy()
cfg_cls235_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls252_1024u = dict()
cfg_cls252_1024u['task'] = 'cls'
cfg_cls252_1024u['model'] = '1024u'
cfg_cls252_1024u['mode'] = 25
cfg_cls252_1024u['use_mask'] = False
cfg_cls252_1024u['n_channels'] = 1
cfg_cls252_1024u['n_diff_classes'] = 1
cfg_cls252_1024u['n_mask_classes'] = 1
cfg_cls252_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls255_1024u = cfg_cls252_1024u.copy()
cfg_cls255_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls262_1024u = dict()
cfg_cls262_1024u['task'] = 'cls'
cfg_cls262_1024u['model'] = '1024u'
cfg_cls262_1024u['mode'] = 26
cfg_cls262_1024u['use_mask'] = False
cfg_cls262_1024u['n_channels'] = 1
cfg_cls262_1024u['n_diff_classes'] = 1
cfg_cls262_1024u['n_mask_classes'] = 1
cfg_cls262_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls265_1024u = cfg_cls262_1024u.copy()
cfg_cls265_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls272_1024u = dict()
cfg_cls272_1024u['task'] = 'cls'
cfg_cls272_1024u['model'] = '1024u'
cfg_cls272_1024u['mode'] = 27
cfg_cls272_1024u['use_mask'] = False
cfg_cls272_1024u['n_channels'] = 1
cfg_cls272_1024u['n_diff_classes'] = 1
cfg_cls272_1024u['n_mask_classes'] = 1
cfg_cls272_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls275_1024u = cfg_cls272_1024u.copy()
cfg_cls275_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls282_1024u = dict()
cfg_cls282_1024u['task'] = 'cls'
cfg_cls282_1024u['model'] = '1024u'
cfg_cls282_1024u['mode'] = 28
cfg_cls282_1024u['use_mask'] = False
cfg_cls282_1024u['n_channels'] = 1
cfg_cls282_1024u['n_diff_classes'] = 1
cfg_cls282_1024u['n_mask_classes'] = 1
cfg_cls282_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls1102_1024u = dict()
cfg_cls1102_1024u['task'] = 'cls'
cfg_cls1102_1024u['model'] = '1024u'
cfg_cls1102_1024u['use_mask'] = False
cfg_cls1102_1024u['n_channels'] = 1
cfg_cls1102_1024u['n_diff_classes'] = 1
cfg_cls1102_1024u['n_mask_classes'] = 1
cfg_cls1102_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls1402_1024u = dict()
cfg_cls1402_1024u['task'] = 'reg'
cfg_cls1402_1024u['model'] = '1024u'
cfg_cls1402_1024u['use_mask'] = False
cfg_cls1402_1024u['n_channels'] = 1
cfg_cls1402_1024u['n_diff_classes'] = 1
cfg_cls1402_1024u['n_mask_classes'] = 1
cfg_cls1402_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls2000_1024u = dict()
cfg_cls2000_1024u['task'] = 'cls'
cfg_cls2000_1024u['model'] = '1024u'
cfg_cls2000_1024u['use_mask'] = True
cfg_cls2000_1024u['n_channels'] = 1
cfg_cls2000_1024u['n_diff_classes'] = 1
cfg_cls2000_1024u['n_mask_classes'] = 1
cfg_cls2000_1024u['predict_crop_size'] = [48, 256, 256]


cfg_cls2001_1024u = dict()
cfg_cls2001_1024u['task'] = 'cls'
cfg_cls2001_1024u['model'] = '1024u'
cfg_cls2001_1024u['use_mask'] = False
cfg_cls2001_1024u['n_channels'] = 1
cfg_cls2001_1024u['n_diff_classes'] = 1
cfg_cls2001_1024u['n_mask_classes'] = 1
cfg_cls2001_1024u['predict_crop_size'] = [48, 256, 256]
