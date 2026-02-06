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
#生成的0box ，1box等
root_path = "/home/lxj/project/TSR/Mamba_Trigger/experiments/val-10/"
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

dataset_predictions  = {}
dataset_ground_truth = {}
for i in data:
    dataset_predictions[i] = data[i]["Mybox"]
    dataset_ground_truth[i] = data[i]["target"]
    
def calculate_iou(box1, box2):
    """计算两个边界框的IoU"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    if x2 < x1 or y2 < y1:
        return 0.0
        
    intersection = (x2 - x1) * (y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = box1_area + box2_area - intersection
    
    return intersection / union if union > 0 else 0.0

def calculate_dataset_ap(dataset_predictions, dataset_ground_truth, iou_threshold=0.5):
    """
    计算整个数据集的AP值（PASCAL VOC方法）
    
    参数:
    dataset_predictions: 字典，键为图片id，值为该图片的预测框列表，每个预测框格式为[x1, y1, x2, y2]
    dataset_ground_truth: 字典，键为图片id，值为该图片的真实框列表，每个真实框格式为[x1, y1, x2, y2]
    iou_threshold: IoU阈值，VOC使用0.5
    
    返回:
    AP值
    """
    import numpy as np
    
    # 初始化
    total_gt = sum(len(gt_boxes) for gt_boxes in dataset_ground_truth.values())
    if total_gt == 0:
        return 0.0
        
    # 获取所有预测框和对应的图片id
    all_predictions = []
    for img_id, pred_boxes in dataset_predictions.items():
        for box in pred_boxes:
            all_predictions.append({
                'box': box,
                'img_id': img_id
            })
            
    if len(all_predictions) == 0:
        return 0.0
    
    # 初始化每张图片真实框的检测状态
    gt_status = {img_id: [False] * len(boxes) for img_id, boxes in dataset_ground_truth.items()}
    
    # 对每个预测框计算IoU并判断是否正确检测
    true_positives = []
    false_positives = []
    
    for pred in all_predictions:
        pred_box = pred['box']
        img_id = pred['img_id']
        
        if img_id not in dataset_ground_truth:
            # 如果图片没有真实框，则为误检
            true_positives.append(0)
            false_positives.append(1)
            continue
            
        gt_boxes = dataset_ground_truth[img_id]
        max_iou = 0
        max_idx = -1
        
        # 找到最匹配的真实框
        for i, gt_box in enumerate(gt_boxes):
            if not gt_status[img_id][i]:
                iou = calculate_iou(pred_box, gt_box)
                if iou > max_iou:
                    max_iou = iou
                    max_idx = i
        
        # 根据IoU阈值判断是否为正确检测
        if max_iou >= iou_threshold and max_idx != -1:
            gt_status[img_id][max_idx] = True
            true_positives.append(1)
            false_positives.append(0)
        else:
            true_positives.append(0)
            false_positives.append(1)
    
    # 计算累积值
    cumsum_tp = np.cumsum(true_positives)
    cumsum_fp = np.cumsum(false_positives)
    
    # 计算precision和recall
    precisions = cumsum_tp / (cumsum_tp + cumsum_fp)
    recalls = cumsum_tp / total_gt
    
    # 将0加入到召回率和精确率列表开头
    recalls = np.concatenate(([0.], recalls))
    precisions = np.concatenate(([0.], precisions))
    
    # VOC方法：从后向前遍历，确保precision递减
    for i in range(len(precisions)-2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i+1])
    
    # 计算AP：对recall每个变化点计算面积
    ap = 0.0
    for i in range(len(recalls)-1):
        ap += (recalls[i+1] - recalls[i]) * precisions[i+1]
    
    return ap

ap = calculate_dataset_ap(dataset_predictions, dataset_ground_truth)
print(f"Dataset AP: {ap:.4f}")