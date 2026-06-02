# -*- coding: utf-8 -*-
import os
import logging
import time
import numpy as np
from skimage import measure

import torch
import torch.nn.functional as F


from testing.utils.data_utils import get_crop_start_end, get_crop_data
from testing.utils.data_utils import downsample_data, downsample_mask
from testing.utils.data_utils import get_average_diameter, get_quantify_data
from testing.utils.data_utils import transform_input_data
from testing.utils.data_utils import save_pred_npy, save_mask_npy
from testing.utils.augment import permute_data, reverse_permute_data, generate_general_permute_keys
from testing.utils.image_vis import plot_mask, plot_image_and_mask, plot_shrink_extend_mask
from testing.utils.amend_dege import shrink_extend_edge
from testing.utils.amend_dege import set_nodule_outside_mask, get_nodule_peak_info


def predict_mask_auto(models, cts,
                      selected_box, z_center=None, batch_size=1, prob_thred=0.5,
                      amend=False, save_mask=False, save_image=False,
                      include_outside=False, include_peak_info=False,
                      use_beforehand=False, output_path='', file_prefix=''):
    if cts.is_ultra_hrct():
        model1, model2 = models.get('mask_model1_1024u'), models.get('mask_model2_1024u')
    elif cts.is_hrct():
        model1, model2 = models.get('mask_model1_1024u'), models.get('mask_model2_1024u')
    else:
        model1, model2 = models.get('mask_model1_512'), models.get('mask_model2_512')

    data = cts.get_raw_data()
    spacing = cts.get_raw_spacing()

    if model1 is None:
        return np.zeros(data.shape, np.uint8), None

    return predict_mask_enhance(model1, model2, data, spacing,
                                selected_box, z_center, batch_size, prob_thred,
                                amend, save_mask, save_image,
                                include_outside, include_peak_info,
                                use_beforehand, output_path, file_prefix)


def predict_mask_enhance(model1, model2, data, spacing,
                         selected_box, z_center=None, batch_size=1, prob_thred=0.5,
                         amend=False, save_mask=False, save_image=False,
                         include_outside=False, include_peak_info=False,
                         use_beforehand=False, output_path='', file_prefix=''):
    logging.info('{}, {}, data shape {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, data.shape))
    logging.info('{}, {}, data spacing {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, spacing))
    logging.info('{}, {}, selected box {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, selected_box))
    logging.info('{}, {}, z_center {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, z_center))

    selected_box = np.array(selected_box, np.float32)
    box = selected_box.copy()
    if z_center is not None and z_center != '':
        z_center = int(np.round(float(z_center)))
    else:
        z_center = int((box[0, 0] + box[0, 1]) // 2)

    crop_size = np.array(model1.get_model_cfg()['predict_crop_size'])
    # 以下操作使包含原box的情况下，并z_center处于中间位置
    z_diff = crop_size[0] - (box[0, 1] - box[0, 0])
    if z_diff > 0:
        # 新增的前面层
        add_front_z = 0
        # 新增的后面层
        add_behind_z = 0
        z_front_num = z_center - box[0, 0]
        z_behind_num = box[0, 1] - z_center
        if z_behind_num >= z_front_num > 0:
            add_front_z = min(z_behind_num - z_front_num, z_diff)
            if add_front_z < z_diff:
                add_front_z = add_front_z + (z_diff - add_front_z) // 2
                add_behind_z = z_diff - add_front_z
        elif z_front_num > z_behind_num > 0:
            add_behind_z = min(z_front_num - z_behind_num, z_diff)
            if add_behind_z < z_diff:
                add_behind_z = add_behind_z + (z_diff - add_behind_z) // 2
                add_front_z = z_diff - add_behind_z
        box[0, 0] = box[0, 0] - add_front_z
        box[0, 1] = box[0, 1] + add_behind_z

    keys = generate_general_permute_keys()[0:1]
    vote_thred = 1
    # 预先预测，原box可能比较大，通过预先预测获取box比较准确的大小
    logging.info('{}, {}, box {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, box))
    mask = _predict(model1, data, None, box, z_center,
                    keys, batch_size, vote_thred,
                    prob_thred=prob_thred, file_prefix=file_prefix)
    if np.sum(mask == 1) == 0 and model2 is not None:
        mask = _predict(model2, data, None, box, z_center,
                        keys, batch_size, vote_thred,
                        prob_thred=prob_thred, file_prefix=file_prefix)
    coords = np.asarray(np.where(mask == 1))
    if not use_beforehand and len(coords[0]) > 0:
        torch.cuda.empty_cache()
        # 根据预先预测结果重新预测
        re_box = np.zeros((3, 2), np.float32)
        re_box[:, 0] = coords.min(axis=1)
        re_box[:, 1] = coords.max(axis=1) + 1
        # 每层mask点数
        z_point_count = np.sum(mask == 1, axis=(1, 2))
        # 最大面层
        z_max = np.argmax(z_point_count)
        re_box[0, 0] = z_max - crop_size[0] // 2
        re_box[0, 1] = re_box[0, 0] + crop_size[0]
        logging.info('{}, {}, re_box {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, re_box))

        keys = generate_general_permute_keys()[0:3]
        vote_thred = 2

        second_mask = None
        if model2 is not None:
            # 获取结节数据
            nodule_data = data[mask == 1]
            if len(nodule_data) > 0:
                # 计算平均密度
                average_density = int(np.round(np.mean(nodule_data)))
                if average_density < -450:
                    logging.info('{}, {}, average density {} use subsolid model'.format(
                        time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, average_density))
                    second_mask = _predict(model2, data, None, re_box, z_center,
                                           keys, batch_size, vote_thred,
                                           prob_thred=prob_thred, file_prefix=file_prefix)
        if second_mask is None or np.sum(second_mask == 1) == 0:
            second_mask = _predict(model1, data, None, re_box, z_center,
                                   keys, batch_size, vote_thred,
                                   prob_thred=prob_thred, file_prefix=file_prefix)
        if np.sum(second_mask == 1) > 0:
            mask = second_mask

    nodule_peak_info = None
    if amend or save_image:
        start_time = time.time()
        # 修正边缘
        ret, result_mask, extend_mask, shrink_mask = \
            shrink_extend_edge(data,
                               mask,
                               spacing,
                               shrink_extend_mask=save_image,
                               file_prefix=file_prefix,
                               log=True)
        logging.info('{}, {}, amend edge run time {:.2f}(s)'.format(
            time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, (time.time() - start_time)))

        # 是否需要结节波峰相关信息(波峰HU值, 波峰HU数量, HU最小值，HU最大值，占比)
        if include_peak_info:
            nodule_peak_info = get_nodule_peak_info(data, result_mask)
            logging.info('{}, {}, nodule_peak_info {}'.format(
                time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, nodule_peak_info))

        # 是否需要结节外部肺部组织，结节mask为1, 外部肺部组织mask为99
        if include_outside:
            set_nodule_outside_mask(data, result_mask)

        if save_image:
            save_result_image(data, result_mask, selected_box, nodule_peak_info,
                              spacing, output_path, file_prefix)
            save_mask_image(data, mask, result_mask, extend_mask, shrink_mask,
                            spacing, output_path, file_prefix)

        # 修正边缘后的mask作为预测结果
        mask = result_mask

    if save_mask:
        save_pred_npy(output_path, file_prefix, mask)

    logging.info('{}, {}, predict mask point count {}'.format(
        time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, np.sum(mask == 1)))

    return mask, nodule_peak_info


def _predict(model, data, mask, box, z_center,
             keys, batch_size, vote_thred,
             prob_thred, file_prefix=''):
    max_pixel = max(box[1, 1] - box[1, 0], box[2, 1] - box[2, 0])
    crop_size = np.array(model.get_model_cfg()['predict_crop_size'])
    if max_pixel > 2 * crop_size[1]:
        y_scales = [3, 4]
    elif max_pixel > 1.5 * crop_size[1]:
        y_scales = [2, 3]
    elif max_pixel > crop_size[1]:
        y_scales = [2]
    else:
        y_scales = [1]
    logging.info('{}, {}, max_pixel {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, max_pixel))
    logging.info('{}, {}, y_scales {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, y_scales))
    result_mask = np.zeros(data.shape, np.uint8)
    for y_scale in y_scales:
        scale = (1, y_scale, y_scale)
        _once_predict(model, data, mask, box, scale,
                      keys, batch_size, vote_thred, result_mask,
                      prob_thred=prob_thred, file_prefix=file_prefix)

    coords = np.asarray(np.where(result_mask == 1))
    if len(coords[0]) > 0:
        crop_start = coords.min(axis=1)
        crop_end = coords.max(axis=1) + 1
        binary_mask = result_mask[crop_start[0]:crop_end[0],
                                  crop_start[1]:crop_end[1],
                                  crop_start[2]:crop_end[2]]
        binary_mask = binary_mask.astype(np.bool)
        label = measure.label(binary_mask, connectivity=1)
        if z_center >= 0:
            z_center_indices = [z_center + z - crop_start[0]
                                for z in range(-1, 2, 1) if 0 <= z_center + z - crop_start[0] < len(label)]
            z_center_label = label[z_center_indices]
            box_crop_start = np.int0(box[:, 0]) - crop_start
            box_crop_size = np.int0(box[:, 1] - box[:, 0])
            box_crop_start[0] = 0
            box_crop_size[0] = len(z_center_label)
            z_center_label = get_crop_data(z_center_label, box_crop_start, box_crop_size,
                                           mode='constant', constant_values=0)
            select_label = np.unique(z_center_label[z_center_label > 0])
        else:
            properties = measure.regionprops(label)
            properties.sort(key=lambda x: x.area, reverse=True)
            select_label = [properties[0].label]

        binary_mask = np.isin(label, select_label)

        result_mask[...] = 0
        result_mask[crop_start[0]:crop_end[0],
                    crop_start[1]:crop_end[1],
                    crop_start[2]:crop_end[2]] = binary_mask.astype(np.uint8)

    return result_mask


def _once_predict(model, data, mask, box, scale,
                  keys, batch_size, vote_thred, result_mask,
                  prob_thred, min_point_count=100, file_prefix=''):
    start_time = time.time()
    max_pixel = max(box[1, 1] - box[1, 0], box[2, 1] - box[2, 0])
    crop_size = np.array(model.get_model_cfg()['predict_crop_size']) * scale
    if max_pixel > 0.8 * crop_size[1]:
        crop_size = np.array(model.get_model_cfg()['predict_big_crop_size']) * scale
    crop_size = np.int0(crop_size)
    crop_start = np.int0((box[:, 0] + box[:, 1]) // 2 - crop_size // 2)
    logging.info('{}, {}, predict crop_size {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, crop_size))
    logging.info('{}, {}, predict crop_start {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, crop_start))

    cfg = model.get_model_cfg()
    n_channels = cfg['n_channels']

    original_data = get_crop_data(data, crop_start, crop_size)
    original_mask = get_crop_data(mask, crop_start, crop_size, mode='constant', constant_values=0) \
        if mask is not None else None
    if scale != (1, 1, 1):
        original_data = downsample_data(original_data, scale)
        original_mask = downsample_mask(original_mask, scale) if mask is not None else None
    original_data = transform_input_data(original_data, n_channels)

    masks = []
    predict_num = len(keys)
    for start_size in range(0, predict_num, batch_size):
        length = min(batch_size, predict_num - start_size)
        cnn_datas = []
        for i in range(length):
            cnn_data = np.empty(original_data.shape, np.float32)
            for j in range(len(cnn_data)):
                cnn_data[j] = permute_data(original_data[j], keys[start_size + i])
            cnn_datas.append(cnn_data)
        cnn_data = np.array(cnn_datas)

        if original_mask is not None:
            prev_masks = []
            for i in range(length):
                prev_mask = permute_data(original_mask, keys[start_size + i])
                prev_masks.append(prev_mask[np.newaxis])
            prev_mask = np.array(prev_masks)
        else:
            prev_mask = None

        _, mask_outputs = model.predict(cnn_data, use_mask=True, prev_mask=prev_mask)
        mask_output = mask_outputs[-1]
        probability = mask_output.sigmoid()

        pred_mask = None
        for new_prob_thred in [prob_thred - 0.05 * i for i in range(10)]:
            pred_mask = probability > new_prob_thred

            mask_point_count = torch.sum(pred_mask == 1).item()
            logging.info('{}, {}, predict prob thred {} mask point count {}'
                         .format(time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, new_prob_thred, mask_point_count))
            if new_prob_thred <= 0.1 or mask_point_count > min_point_count:
                break
        if scale != (1, 1, 1):
            pred_mask = F.interpolate(pred_mask.float(), scale_factor=scale, mode='nearest')

        for i in range(length):
            mask = pred_mask[i][0].cpu().numpy()
            mask = reverse_permute_data(mask, keys[start_size + i])
            masks.append(mask)

    masks = np.array(masks)
    vote_mask = np.sum(masks, axis=0)
    mask = np.zeros(vote_mask.shape, np.uint8)
    mask[vote_mask >= max(1, vote_thred)] = 1

    start = (crop_start >= 0) * crop_start
    fix_start = (crop_start < 0) * np.abs(crop_start)
    length = np.minimum(crop_start + crop_size, result_mask.shape) - start
    result_mask[start[0]:start[0] + length[0],
                start[1]:start[1] + length[1],
                start[2]:start[2] + length[2]] += mask[fix_start[0]:fix_start[0] + length[0],
                                                       fix_start[1]:fix_start[1] + length[1],
                                                       fix_start[2]:fix_start[2] + length[2]]
    result_mask[result_mask > 1] = 1

    logging.info('{}, {}, predict run time {:.2f}(s)'.format(
        time.strftime('%Y-%m-%d %H:%M:%S'), file_prefix, (time.time() - start_time)))


def save_result_image(data, mask, box, nodule_peak_info, spacing, output_path, file_prefix):
    start_time = time.time()
    mask_point_count = np.sum(mask == 1)
    if mask_point_count > 0:
        volume, average_density, specific_gravity = get_quantify_data(data, mask, spacing)
        average_diameter = get_average_diameter(volume)
        print('')
        print(file_prefix, '体积 =', volume, '(mm^3)')
        print(file_prefix, '平均直径 =', average_diameter, '(mm)')
        print(file_prefix, '平均密度 =', average_density)
        print(file_prefix, '比重 =', specific_gravity)
        print('')

    coords = np.asarray(np.where(mask == 1))
    if len(coords[0]) > 0:
        coord_start = coords.min(axis=1)
        coord_end = coords.max(axis=1) + 1
        z_num = coord_end[0] - coord_start[0] + 4
        image_height = max(coord_end[1] - coord_start[1], coord_end[2] - coord_start[2], 200)
        crop_start, crop_end = get_crop_start_end(coord_start, coord_end, (z_num, image_height, image_height))
        show_data = data[crop_start[0]:crop_end[0],
                         crop_start[1]:crop_end[1],
                         crop_start[2]:crop_end[2]]
        show_mask = mask[crop_start[0]:crop_end[0],
                         crop_start[1]:crop_end[1],
                         crop_start[2]:crop_end[2]]
        box = box.copy()
        box[:, 0] = box[:, 0] - crop_start
        box[:, 1] = box[:, 1] - crop_start
        print(file_prefix, 'plot image and mask z_start, z_end', crop_start[0], crop_end[0])
        plot_image_and_mask(show_data,
                            show_mask,
                            spacing=spacing,
                            show_whole_hist=True,
                            rect=box,
                            z_start=crop_start[0],
                            stride=1,
                            show=False,
                            save=True,
                            file_path=os.path.join(output_path, file_prefix + '_result.png'))

        plot_mask(show_data,
                  show_mask,
                  spacing=spacing,
                  show_whole_hist=True,
                  nodule_peak_info=nodule_peak_info,
                  z_start=crop_start[0],
                  stride=1,
                  show=False,
                  save=True,
                  file_path=os.path.join(output_path, file_prefix + '_hist.png'))
        print('plot image run time {:.2f}(s)'.format(time.time() - start_time))


def save_mask_image(data, all_mask, result_mask, extend_mask, shrink_mask, spacing, output_path, file_prefix):
    save_mask_npy(output_path, file_prefix, all_mask)
    file_path = os.path.join(output_path, file_prefix + '_mask.png')
    plot_shrink_extend_mask(data, all_mask, result_mask, extend_mask, shrink_mask, spacing, file_path)
