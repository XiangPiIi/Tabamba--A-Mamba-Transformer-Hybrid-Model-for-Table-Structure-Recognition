from paddleocr.ppocr.utils.logging import get_logger
from paddleocr.ppstructure.utility import parse_args
from paddleocr.tools.infer.predict_system import TextSystem
import os
import copy
import numpy as np
import json
import json
import cv2
import warnings
import tqdm
# 忽略所有的 DeprecationWarning 警告
warnings.filterwarnings('ignore', category=DeprecationWarning)

#####################################################################
"""_summary_
本文件为获取OCR填充结果的文件，只需更改image_path这一处路径即可。
（需要保证运行完infer-for.py）生成"_output/new_json.json"生成Box才行。
最终生成结果为 image_path/XX_output/XXXXX_Content.html
    
"""
image_path="/data/Mircosoft_and_Beijing/data/dataset_20240905/審計報告/test/"
#image_path="/rxhui/lxj/workspace/table_rec/temp/temp2/MyTestBug/tsr_Only_VmambaBlock_HybridDecoder_Shared_Decoder_EmptyCell_Trigger/notebooks/img/"
#####################################################################




#boxjson的路径
root_path=image_path[:-1] + "_output/new_json.json"
#输出html的路径为boxjson的路径，因此只需要一个变量即可
folder_path = image_path[:-1] + "_output/"
logger = get_logger()
args = parse_args()
args.det_model_dir="/data/Mircosoft_and_Beijing/data/ch_PP-OCRv4_det_server_infer"
args.rec_model_dir="/data/Mircosoft_and_Beijing/data/ch_PP-OCRv4_rec_server_infer"
args.rec_char_dict_path="/data/Mircosoft_and_Beijing/data/ppocr_keys_v1.txt"
args.vis_font_path="/data/Mircosoft_and_Beijing/data/simfang.ttf"
args.recovery=True
text_system = TextSystem(args)
def expand(pix, det_box, shape):
    x0, y0, x1, y1 = det_box
    #     print(shape)
    h, w, c = shape
    tmp_x0 = x0 - pix
    tmp_x1 = x1 + pix
    tmp_y0 = y0 - pix
    tmp_y1 = y1 + pix
    x0_ = tmp_x0 if tmp_x0 >= 0 else 0
    x1_ = tmp_x1 if tmp_x1 <= w else w
    y0_ = tmp_y0 if tmp_y0 >= 0 else 0
    y1_ = tmp_y1 if tmp_y1 <= h else h
    return x0_, y0_, x1_, y1_
def sorted_boxes(dt_boxes):
    """
    Sort text boxes in order from top to bottom, left to right
    args:
        dt_boxes(array):detected text boxes with shape [4, 2]
    return:
        sorted boxes(array) with shape [4, 2]
    """
    num_boxes = dt_boxes.shape[0]
    sorted_boxes = sorted(dt_boxes, key=lambda x: (x[0][1], x[0][0]))
    _boxes = list(sorted_boxes)

    for i in range(num_boxes - 1):
        for j in range(i, -1, -1):
            if abs(_boxes[j + 1][0][1] - _boxes[j][0][1]) < 10 and \
                    (_boxes[j + 1][0][0] < _boxes[j][0][0]):
                tmp = _boxes[j]
                _boxes[j] = _boxes[j + 1]
                _boxes[j + 1] = tmp
            else:
                break
    return _boxes
def _ocr(img,text_detector,text_recognizer):
    h, w = img.shape[:2]
    dt_boxes, det_elapse = text_detector(copy.deepcopy(img))
    dt_boxes = sorted_boxes(dt_boxes)

    r_boxes = []
    for box in dt_boxes:
        x_min = max(0, box[:, 0].min() - 1)
        x_max = min(w, box[:, 0].max() + 1)
        y_min = max(0, box[:, 1].min() - 1)
        y_max = min(h, box[:, 1].max() + 1)
        box = [x_min, y_min, x_max, y_max]
        r_boxes.append(box)
    dt_boxes = np.array(r_boxes)
    logger.debug("dt_boxes num : {}, elapse : {}".format(
        len(dt_boxes), det_elapse))
    if dt_boxes is None:
        return None, None

    img_crop_list = []
    for i in range(len(dt_boxes)):
        det_box = dt_boxes[i]
        x0, y0, x1, y1 = expand(2, det_box, img.shape)
        text_rect = img[int(y0):int(y1), int(x0):int(x1), :]
        img_crop_list.append(text_rect)
    rec_res, rec_elapse = text_recognizer(img_crop_list)
    logger.debug("rec_res num  : {}, elapse : {}".format(
        len(rec_res), rec_elapse))
    return dt_boxes, rec_res, det_elapse, rec_elapse

def iou(box1, box2):
    """
    计算两个框的 IoU (Intersection over Union)
    box1, box2 格式 [x1, y1, x2, y2]
    """
    # 计算交集区域的左上角和右下角坐标
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])

    # 如果没有交集，IoU为0
    if x1_inter >= x2_inter or y1_inter >= y2_inter:
        return 0.0

    # 计算交集区域的面积
    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)

    # 计算两个框的面积
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # 计算并集面积
    union_area = box1_area + box2_area - inter_area

    # 计算IoU
    return inter_area / union_area

def assign_boxes_to_predictboxes(PredictBox, OCRBox, OCRtext, iou_threshold=0.5):
    """
    给定预测框和OCR框，按IoU值分配OCR框到对应的预测框
    输入：
    PredictBox：预测框，格式为二维数组 [[x1, y1, x2, y2], ...]
    OCRBox：OCR框，格式为二维数组 [[x1, y1, x2, y2], ...]
    OCRtext：OCR框对应的文本，格式为一维数组 [text1, text2, ...]
    iou_threshold：IoU阈值，默认为 0.5
    返回：
    result_dict：一个字典，键为PredictBox的索引，值为该框对应的OCR框和文本的列表
    """

    # 初始化一个字典来存储每个预测框的OCR框和文本
    result_dict = {i: {"boxes": [], "texts": [], "predict_Box": PredictBox[i]} for i in range(len(PredictBox))}
    
    # 遍历每个OCR框
    for i, ocr_box in enumerate(OCRBox):
        ocr_text = OCRtext[i]
        
        max_iou = 0
        max_iou_index = -1
        
        # 遍历每个预测框，计算OCR框与预测框的IoU
        for j, pred_box in enumerate(PredictBox):
            iou_score = iou(pred_box, ocr_box)
            
            # 如果IoU大于当前最大值，则更新最大IoU和对应的预测框
            if iou_score > max_iou:
                max_iou = iou_score
                max_iou_index = j
        
        # 如果最大IOU大于阈值，将OCR框和文本分配给该预测框
        if  max_iou_index != -1:
            result_dict[max_iou_index]["boxes"].append(ocr_box)
            result_dict[max_iou_index]["texts"].append(ocr_text)

    # 对每个预测框的OCR文本进行排序，按左到右、上到下排序
    for key in result_dict:
        boxes = result_dict[key]["boxes"]
        texts = result_dict[key]["texts"]
        
        # 根据左上角的 x 和 y 坐标进行排序
        sorted_indices = sorted(range(len(boxes)), key=lambda i: (boxes[i][1], boxes[i][0]))  # 根据y, x坐标排序
        result_dict[key]["boxes"] = [boxes[i] for i in sorted_indices]
        result_dict[key]["texts"] = [texts[i] for i in sorted_indices]

    # 拼接每个框的文本
    for key in result_dict:
        result_dict[key]["merged_text"] = " ".join(result_dict[key]["texts"])
    
    return result_dict


def get_OCR(img_array):
    print(img_array.shape)
    dt_boxes, rec_res, det_elapse, rec_elapse=_ocr(img_array,text_system.text_detector,text_system.text_recognizer)
    return ''.join(t[0] for t in rec_res)
    
def write_html_file(file_path, html_content):
    """
    将 HTML 内容写入文件。
    :param file_path: 文件路径
    :param html_content: 要写入的 HTML 内容
    """
    try:
        with open(file_path, 'w', encoding='utf-8') as file:
            file.write(html_content)
        print(f"HTML 文件已写入到 {file_path}")
    except Exception as e:
        print(f"写入 HTML 文件时出错: {e}")

def replace_placeholders(text, res):
    text = text.replace("placeholder", "").replace("\n", "").replace("\\", "")
    for item in res:
        text = text.replace("[]", item, 1)
    return text.replace("[]", "")

# 读取json数据文件
with open(root_path, 'r') as f:
    data = json.load(f)

# 遍历数据中的每个图像
for img_filename in tqdm.tqdm(data):
    img_path = os.path.join(image_path, img_filename)
    print(img_path)
    
    # 检查文件是否存在，如果不存在尝试用png格式读取
    if not os.path.exists(img_path):
        img_path = img_path[:-3] + "png"
    
    # 读取图像
    image = cv2.imread(img_path)
    
    # OCR识别
    text = []
    detection_boxes, recognition_results, detection_time, recognition_time = _ocr(image,text_system.text_detector,text_system.text_recognizer)
    
    # 提取识别结果的文本
    recognized_text = [result[0] for result in recognition_results]
    
    # 分配框
    assigned_boxes = assign_boxes_to_predictboxes(data[img_filename], detection_boxes, recognized_text)

    
    for box_key, box_value in assigned_boxes.items():
        # 如果OCR没有识别到文本
        if not box_value['merged_text']:
            # 提取边界框的坐标
            x1, y1, x2, y2 = box_value['predict_Box']
            
            # 如果边界框无效，跳过
            if x1 >= x2 or y1 >= y2:
                continue
            
            # 根据边界框坐标裁剪图像区域
            extracted_region = image[y1:y2, x1:x2]
            
            # 对裁剪区域进行OCR识别
            ocr_text = get_OCR(extracted_region)
            box_value['merged_text'] = ocr_text
    
    # 获取最终的文本结果
    final_text = [assigned_boxes[key]["merged_text"] for key in assigned_boxes]
    
    # 读取原始HTML文件
    with open(os.path.join(os.path.dirname(root_path), os.path.splitext(img_filename)[0] + ".html"), 'r', encoding='utf-8') as f:
        html_content = f.read()
    
    # 替换HTML中的占位符
    updated_html_content = replace_placeholders(html_content, final_text)
    
    # 写入更新后的HTML文件
    output_html_path = os.path.join(folder_path, img_filename.split(".")[0] + "_Content.html")
    print(folder_path)
    write_html_file(output_html_path, updated_html_content)
    
    


    