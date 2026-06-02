# -*- coding: utf-8 -*-
import time
import logging
import numpy as np

from testing.utils.box_utils import NoduleBox, nms, nodule_standard2raw
from testing.utils.data_utils import sigmoid
from testing.utils.data_utils import get_anchor_coords, get_crop_data
from testing.utils.data_utils import transform_input_data


def transform_loc_output(loc_output, stride, anchor_sizes, variances, crop_coords):
    # 获取anchor在z, y, x轴上的中心点坐标
    z_center_anchors, y_center_anchors, x_center_anchors = get_anchor_coords(loc_output.shape[1:4], stride)

    loc_output[:, :, :, :, :, 0] = sigmoid(loc_output[:, :, :, :, :, 0])
    loc_output[:, :, :, :, :, 1] = crop_coords[:, 0].reshape((-1, 1, 1, 1, 1)) + \
                                   z_center_anchors.reshape((-1, 1, 1, 1)) + \
                                   loc_output[:, :, :, :, :, 1] * variances[0] * anchor_sizes
    loc_output[:, :, :, :, :, 2] = crop_coords[:, 1].reshape((-1, 1, 1, 1, 1)) + \
                                   y_center_anchors.reshape((1, -1, 1, 1)) + \
                                   loc_output[:, :, :, :, :, 2] * variances[1] * anchor_sizes
    loc_output[:, :, :, :, :, 3] = crop_coords[:, 2].reshape((-1, 1, 1, 1, 1)) + \
                                   x_center_anchors.reshape((1, 1, -1, 1)) + \
                                   loc_output[:, :, :, :, :, 3] * variances[2] * anchor_sizes
    loc_output[:, :, :, :, :, 4] = np.exp(loc_output[:, :, :, :, :, 4] * variances[3]) * anchor_sizes

    return loc_output


def extract_nodule_boxes(loc_output, spacing, lung_mask, prob_thred):
    nodule_boxes = []
    data_shape = lung_mask.shape
    anchor_filtered = loc_output[np.where(loc_output[:, :, :, :, :, 0] > prob_thred)]
    for anchor in anchor_filtered:
        probability, z, y, x, y_diameter = anchor
        diameter = y_diameter * spacing[1]
        zz, yy, xx = int(np.round(z)), int(np.round(y)), int(np.round(x))
        loc_ok = (0 <= zz <= data_shape[0] - 1) and (0 <= yy <= data_shape[1] - 1) and (0 <= xx <= data_shape[2] - 1)
        if diameter < 1.5 or not loc_ok or lung_mask[zz, yy, xx] == 0:
            continue
        nodule_boxes.append(NoduleBox(z, y, x, diameter, 1, probability))

    nodule_boxes = sorted(nodule_boxes, key=lambda x: x.probability, reverse=True)

    nodule_boxes = nms(nodule_boxes, spacing=spacing, iou_thred=0.01)

    return nodule_boxes


def get_crop_coords_edge(data, crop_size, crop_overlap):
    side = crop_size - crop_overlap
    num = np.int0(np.ceil(data.shape / side))

    crop_coords = np.empty((num[0] * num[1] * num[2], 3), np.int)

    idx = 0
    for z_i in range(num[0]):
        for y_i in range(num[1]):
            for x_i in range(num[2]):
                z_start = max(0, data.shape[0] - side[0]) if z_i == num[0] - 1 else z_i * side[0]
                y_start = max(0, data.shape[1] - side[1]) if y_i == num[1] - 1 else y_i * side[1]
                x_start = max(0, data.shape[2] - side[2]) if x_i == num[2] - 1 else x_i * side[2]

                crop_coords[idx] = [z_start - crop_overlap[0] // 2,
                                    y_start - crop_overlap[1] // 2,
                                    x_start - crop_overlap[2] // 2]
                idx += 1

    return crop_coords


def get_crop_coords_not_edge(data, crop_size, crop_overlap):
    side = crop_size - crop_overlap
    num = np.int0(np.ceil((data.shape - crop_size) / side)) + 1

    crop_coords = np.empty((num[0] * num[1] * num[2], 3), np.int)

    idx = 0
    for z_i in range(num[0]):
        for y_i in range(num[1]):
            for x_i in range(num[2]):
                z_start = max(0, data.shape[0] - crop_size[0]) if z_i == num[0] - 1 else z_i * side[0]
                y_start = max(0, data.shape[1] - crop_size[1]) if y_i == num[1] - 1 else y_i * side[1]
                x_start = max(0, data.shape[2] - crop_size[2]) if x_i == num[2] - 1 else x_i * side[2]

                crop_coords[idx] = [z_start,
                                    y_start,
                                    x_start]
                idx += 1

    return crop_coords


def predict_loc_auto(models, cts, batch_size, top_k=100):
    if cts.is_ultra_hrct():
        model1, model2 = models.get('loc_model1_1024u'), models.get('loc_model2_1024u')
    elif cts.is_hrct():
        model1, model2 = models.get('loc_model1_1024'), models.get('loc_model2_1024')
    else:
        model1, model2 = models.get('loc_model1_512'), models.get('loc_model2_512')

    if model1 is None:
        model1, model2 = models.get('loc_model1_512'), models.get('loc_model2_512')

    return predict_loc_enhance(model1, cts, batch_size, top_k=top_k)


def predict_loc_enhance(model, cts, batch_size, prob_thred=None, top_k=100):
    start_time = time.time()

    cfg = model.get_model_cfg()
    uid = cts.get_series_instance_uid()

    scale = (1, 1, 1)
    if cts.is_ultra_hrct():
        if cfg['model'] == '512':
            scale = (1, 4, 4)
        elif cfg['model'] == '1024':
            scale = (1, 2, 2)
        cts.preprocess_1024u(check_spacing=True, segment=False, scale=scale)
    elif cts.is_hrct():
        if cfg['model'] == '512':
            scale = (1, 2, 2)
        cts.preprocess_1024(check_spacing=True, segment=True, scale=scale)
    else:
        cts.preprocess_512(check_spacing=True, segment=True, scale=scale)

    logging.info('{}, {}, Preprocess run time {:.2f}(s)'.format(
        time.strftime('%Y-%m-%d %H:%M:%S'), uid, time.time() - start_time))
    start_time = time.time()

    data = cts.get_standard_data()
    spacing = cts.get_standard_spacing()
    lung_mask = cts.get_lung_mask()
    lung_box = cts.get_lung_box()

    logging.info('{}, {}, data shape = {} spacing = {} lung_box = {}'.format(
        time.strftime('%Y-%m-%d %H:%M:%S'), uid, data.shape, spacing, lung_box))

    n_channels = cfg['n_channels']
    loc_strides = np.array(cfg['loc_strides'])
    anchor_sizes = np.array(cfg['anchor_sizes'])
    variances = np.array(cfg['variances'])
    loc_anchors = np.array(cfg['loc_anchors'])
    crop_size = np.array(cfg['predict_crop_size'])
    if data.shape[0] > crop_size[0]:
        crop_size = np.array(cfg['predict_big_crop_size'])
    crop_overlap = np.array(cfg['predict_crop_overlap'])
    crop_edge = cfg['predict_crop_edge']
    prob_thred = cfg['prob_thred'] if prob_thred is None else prob_thred

    logging.info('{}, {}, Nodule detection, prob_thred={}'.format(
        time.strftime('%Y-%m-%d %H:%M:%S'), uid, prob_thred))

    if data.shape[0] <= crop_size[0]:
        crop_overlap[0] = crop_size[0] - data.shape[0]
    if crop_edge:
        crop_coords = get_crop_coords_edge(data, crop_size, crop_overlap)
    else:
        crop_coords = get_crop_coords_not_edge(data, crop_size, crop_overlap)

    nodule_boxes = []
    predict_num = len(crop_coords)
    for start_size in range(0, predict_num, batch_size):
        # predict_start_time = time.time()

        length = min(batch_size, predict_num - start_size)
        if length == 1:
            input_data = get_crop_data(data, crop_coords[start_size], crop_size)
            input_data = transform_input_data(input_data, n_channels)
            input_datas = input_data[np.newaxis]
        else:
            input_datas = []
            for j in range(length):
                input_data = get_crop_data(data, crop_coords[start_size + j], crop_size)
                input_data = transform_input_data(input_data, n_channels)
                input_datas.append(input_data)
            input_datas = np.array(input_datas)

        loc_outputs, _ = model.predict(input_datas, use_loc=True)
        for loc in range(len(loc_anchors)):
            loc_output = model.transform_loc_output(loc_outputs[loc], loc_strides[loc], anchor_sizes[loc], variances,
                                                    crop_coords[start_size:start_size+length])
            nodule_boxes += extract_nodule_boxes(loc_output.cpu().numpy(),
                                                 spacing, lung_mask, prob_thred=prob_thred)

        # logging.info('{}, {}, Predict {} to {}/{} run time {:.2f}(s)'.format(
        #     time.strftime('%Y-%m-%d %H:%M:%S'), uid, start_size + 1, start_size + length, predict_num,
        #     time.time() - predict_start_time))

    logging.info('{}, {}, Predict run time {:.2f}(s)'.format(
        time.strftime('%Y-%m-%d %H:%M:%S'), uid, time.time() - start_time))

    nodule_boxes = nodule_standard2raw(nodule_boxes,
                                       cts.get_standard_spacing(),
                                       cts.get_raw_spacing(),
                                       start=lung_box[:, 0])

    nodule_boxes = sorted(nodule_boxes, key=lambda x: x.probability, reverse=True)

    nodule_boxes = nms(nodule_boxes, spacing=spacing, iou_thred=0.001)

    nodule_boxes = nodule_filter(nodule_boxes, top_k=top_k, prob_thred=prob_thred)

    return nodule_boxes


def nodule_filter(nodule_boxes, top_k, prob_thred):
    nodule_boxes_new = []

    for box in nodule_boxes:
        if box.probability > prob_thred:
            nodule_boxes_new.append(box)

    if len(nodule_boxes_new) > top_k:
        nodule_boxes_new = nodule_boxes_new[0:top_k]

    return nodule_boxes_new
