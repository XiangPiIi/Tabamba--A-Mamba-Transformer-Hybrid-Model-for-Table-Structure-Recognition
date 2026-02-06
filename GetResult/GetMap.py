"""
本文件将多个box生成到原始的文件 all_box_data.json
【
    【"fie_name": {"Mybox": [],"target": []}】，
    【"fie_name": {"Mybox": [],"target": []}】，
    【"fie_name": {"Mybox": [],"target": []}】，
    【"fie_name": {"Mybox": [],"target": []}】，
    【"fie_name": {"Mybox": [],"target": []}】，
】
"""
from tqdm import trange
import numpy as np

import json
import multiprocessing
from typing import Tuple, List, Sequence
import tokenizers as tk
from PIL import Image
from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score
import os
#生成的0box ，1box等
root_path = "/home/lxj/project/TSR/Mamba_Trigger/experiments/val/"
#图像的位置
image_path = f"/home/lxj/download/pubtabnet/val/"
#推理时GPU数量（与box.json一致）
GPU_NUM = 1


def convert_to_corners(x, y, w, h):
    # 计算左上角和右下角坐标
    x1 = x - w / 2
    y1 = y - h / 2
    x2 = x + w / 2
    y2 = y + h / 2
    return int(np.round(x1)), int(np.round(y1)), int(np.round(x2)), int(np.round(y2))
def rescale_bbox(
    bbox,
    src: Tuple[int, int],
    tgt: Tuple[int, int]
):
    assert len(src) == len(tgt) == 2
    # 448尺度返回
    bbox = [i * src[0] for i in bbox]
    # resize到原来的尺度
    ratio = [tgt[0] / src[0], tgt[1] / src[1]] * 2
    bbox = [[int(np.round(i * j)) for i, j in zip(entry, ratio)] for entry in bbox]
    #原来的尺度进行角度转换
    bbox = [convert_to_corners(box[0], box[1], box[2], box[3]) for box in bbox]
    return bbox

TASK_TOKENS = ["[table]", "[html]", "[cell]", "[bbox]", "[cell+bbox]"]
def bbox_str_to_token_list(
    seq: str, splitter: tk.pre_tokenizers.PreTokenizer = None
) -> List[List[int]]:
    """
    Note the out could be an empty list

    return
    [[ymin, xmin, ymax, xmax],
     [ymin, xmin, ymax, xmax],
    ...
    ]
    """

    seq = seq.split("<eos>")[0]

    token_black_list = ["<eos>", "<pad>", *TASK_TOKENS]
    for i in token_black_list:
        seq = seq.replace(i, "")

    if not splitter:
        splitter = tk.pre_tokenizers.Split(pattern=" ", behavior="removed")

    seq = splitter.pre_tokenize_str(seq)
    seq = [int(i[0].split("-")[1]) for i in seq]

    rounded_seq_len = len(seq) // 4 * 4
    out = [seq[i : i + 4] for i in range(0, rounded_seq_len, 4)]
    return out

if not os.path.exists(root_path + 'all_box_data.json'):
    all_data = {
        "fie_name": [],
        "Mybox": [],
        "target": []
    }
    #读取box
    for i in range(GPU_NUM):
        box_p = root_path + str(i) + "box.json"
        with open(box_p, 'r') as f:
            data = json.load(f)
            all_data["fie_name"].extend(data["fie_name"])
            all_data["Mybox"].extend(data["Mybox"])
            all_data["target"].extend(data["target"])
    eos = 1
    all_dict = {}
    for i  in trange(len(all_data["fie_name"])):
        impath = image_path + all_data["fie_name"][i]
        image = Image.open(impath).convert("RGB")
        image_size = image.size
        #pred_bbox = vocab.decode(res, skip_special_tokens=False)
        #pred_bbox = bbox_str_to_token_list(pred_bbox)
        
        resultbox = np.round(all_data["Mybox"][i]).astype(int).tolist()
        res = []
        res = np.reshape(all_data["target"][i], (-1, 4))
        
        res = rescale_bbox(res,(448,448),image_size)
        #res = rescale_bbox(res, src=(1, 1), tgt=image_size)
        #pred_bbox = vocab.decode(res, skip_special_tokens=False)
        #pred_bbox = bbox_str_to_token_list(pred_bbox)
        #resbox = rescale_bbox(pred_bbox, src=(448, 448), tgt=image_size)
        res = [sublist for sublist in res if sublist != (0,0,0,0)]
        all_dict[all_data["fie_name"][i]] = {"Mybox":resultbox,"target":res}
    with open(root_path + 'all_box_data.json', 'w') as f:
        f.write(json.dumps(all_dict))
    
    print("***************************************all_box_data.json已经生成*******************************")
    data = all_dict
else:
    with open(root_path + 'all_box_data.json', 'r') as f:
        data = json.load(f)

def calculate_iou(box1, box2):
    """
    计算两个框的IoU
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - intersection_area

    iou = intersection_area / union_area if union_area > 0 else 0
    return iou

def calculate_ap(precision, recall):
    """
    计算平均精度（AP）
    """
    m_precision = np.concatenate(([0.0], precision, [0.0]))
    m_recall = np.concatenate(([0.0], recall, [1.0]))

    for i in range(len(m_precision) - 2, -1, -1):
        m_precision[i] = max(m_precision[i], m_precision[i + 1])

    indices = np.where(m_recall[1:] != m_recall[:-1])[0] + 1
    ap = np.sum((m_recall[indices] - m_recall[indices - 1]) * m_precision[indices])
    return ap

def compute_mAP(predict_boxes_list, target_boxes_list, iou_threshold=0.5):
    """
    计算整个数据集的mAP
    """
    average_precisions = []

    for predict_boxes, target_boxes in zip(predict_boxes_list, target_boxes_list):
        if len(predict_boxes) == 0 or len(target_boxes) == 0:
            continue

        average_precision = 0.0
        for predict_box in predict_boxes:
            max_iou = 0.0
            for target_box in target_boxes:
                # 计算每个预测框与目标框之间的IoU
                iou = calculate_iou(predict_box, target_box)
                max_iou = max(max_iou, iou)

            if max_iou >= iou_threshold:
                precision = 1.0
                recall = 1.0
            else:
                precision = 0.0
                recall = 0.0

            average_precision += precision

        average_precision /= len(predict_boxes)
        average_precisions.append(average_precision)

    mAP = np.mean(average_precisions)
    return mAP
predict_boxes_list = []
target_boxes_list = []
Res = []
for i in data:
    predict_boxes_list.append(data[i]["Mybox"])
    target_boxes_list.append(data[i]["target"])
Res = []



def compute_mAP_for_threshold(iou_threshold, predict_boxes_list, target_boxes_list):
    # 计算mAP，封装成函数，以便在进程池中使用
    mAP = compute_mAP(predict_boxes_list, target_boxes_list, iou_threshold / 100)
    return (iou_threshold, mAP)

# 设置进程池的大小，可以根据系统的 CPU 核心数调整
pool = multiprocessing.Pool(processes=multiprocessing.cpu_count())
# 使用 map 函数进行并行计算
thresholds = range(50, 96, 5)
results = pool.starmap(compute_mAP_for_threshold, [(threshold, predict_boxes_list, target_boxes_list) for threshold in thresholds])
# 关闭进程池
pool.close()
pool.join()


# 将结果整理到 Res 列表中并打印
Res = []
for iou_threshold, mAP in results:
    Res.append(mAP)
    print(f"mAP@{iou_threshold}: {mAP}")
print("mAP50-95:",sum(Res) / len(Res))
