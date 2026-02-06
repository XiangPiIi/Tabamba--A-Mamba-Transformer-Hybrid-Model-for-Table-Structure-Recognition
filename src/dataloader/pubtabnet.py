from typing import Any, Literal, Union
from pathlib import Path
import jsonlines
from typing import List
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import numpy as np

def convert_bbox(x1, y1, x2, y2):
    # 计算中心点坐标和宽高
    x = (x1 + x2) / 2
    y = (y1 + y2) / 2
    w = x2 - x1
    h = y2 - y1
    return x, y, w, h

def bbox_augmentation_resize(
    bbox: List[int], image_size: List[int], target_size: int
) -> List[int]:
    """Modify the bbox coordinates according to the image resizing."""
    # Assuming the bbox is [xmin, ymin, xmax, ymax]
    assert len(image_size) == 2
    ratio = [target_size / i for i in image_size]
    ratio = ratio * 2
    bbox = [int(round(i * j)) for i, j in zip(bbox, ratio)]
    bbox = convert_bbox(bbox[0], bbox[1], bbox[2], bbox[3])
    bbox = [i / target_size for i in bbox]
    return bbox
# average html annotation length: train: 181.327 149.753
# samples train: 500777, val: 9115
class PubTabNet(Dataset):
    def __init__(
        self,
        root_dir: Union[Path, str],
        json_html: Union[Path, str],
        label_type: Literal["structure", "structure+content+bbox"],  # will add more options
        split: Literal["train", "val"],
        transform: transforms = None,
    ) -> None:
        super().__init__()

        self.root_dir = root_dir
        self.split = split
        self.label_type = label_type
        self.transform = transform
        print()
        self.img_html_pair = self.process_json_annotations(
            Path(root_dir) / json_html, split
        )

    def process_json_annotations(self, json_file_dir: Path, split: str):
        img_html_pair = list()
        with jsonlines.open(json_file_dir) as f:
            for obj in f:
                if obj["split"] == split:
                    img_html_pair.append((obj["filename"], obj["html"]))

        return img_html_pair

    def __len__(self):
        return len(self.img_html_pair)

    def __getitem__(self, index: int) -> Any:


        obj = self.img_html_pair[index]

        img = Image.open(Path(self.root_dir) / self.split / obj[0]) 
        img_size = img.size #(w,h)
        if self.transform:
            img = self.transform(img)
        tgt_size = img.shape[-1]
        sample = dict(filename=obj[0], image=img)
        bboxes = [
            entry["bbox"]
            for entry in obj[1]["cells"]
            if "bbox" in entry
            and entry["bbox"][0] < entry["bbox"][2]
            and entry["bbox"][1] < entry["bbox"][3]
        ]

        bboxes[:] = [
            i
            for entry in bboxes
            for i in bbox_augmentation_resize(entry, img_size, tgt_size)
        ]
        #bboxes_proceess = [bboxes[i:i+4] for i in range(0, len(bboxes), 4)]
        #bbox_iter = iter(bboxes_proceess)
        #updated_tokens_with_individual_bbox = []
        #for token in obj[1]['structure']['tokens']:
        #    updated_tokens_with_individual_bbox.append(token)
        #    if token == "[]":
        #        # 插入 bbox 的四个数字，分别作为单独的 token
        #        updated_tokens_with_individual_bbox.extend(map(str, next(bbox_iter)))
        
        #updated_tokens_with_individual_bbox = [token for token in updated_tokens_with_individual_bbox if token.isdigit() or token == "[]"]

        
        if self.label_type == "structure":
            sample["structure"] = obj[1]["structure"]["tokens"]
            sample["bbox"] = bboxes #updated_tokens_with_individual_bbox
            sample["bbox_len"] = len(bboxes)
            sample["img_size"] = img_size
        else:
            raise NotImplementedError

        return sample


