# Tabamba

This repository contains the **official implementation** of our paper [Tabamba: a Mamba-Transformer hybrid model for table structure recognition](https://dlnext.acm.org/doi/10.1007/s00530-026-02276-z), published in *Multimedia Systems* (2026).

## Citation

If you use our code or experimental results, please cite our paper.

```bibtex
@article{xiang2026tabamba,
  author  = {Xiang, Junqi and Li, Xingjie and Wu, Hong},
  title   = {{Tabamba}: a {Mamba-Transformer} hybrid model for table structure recognition},
  journal = {Multimedia Systems},
  year    = {2026},
  volume  = {32},
  pages   = {290},
  doi     = {10.1007/s00530-026-02276-z}
}
```

## Environment Setup

conda create -n adp python=3.9.12

pip install ./Mamba_Trigger/requirements.txt



## DateSet prepare

- download pubtabnet in https://github.com/ibm-aur-nlp/PubTabNet
- change the  dateset config in ./Mamba_Trigger/configs/dataset/pubtabnet.yaml 
- change the dateset path in ./Mamba_Trigger/src/main.py



## train

```
cd ./Mamba_Trigger

conda activate adp

export CUDA_VISIBLE_DEVICES=0,1 TORCH_DISTRIBUTED_DEBUG=DETAIL PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HYDRA_FULL_ERROR=1 && cd src && source $(conda info --base)/etc/profile.d/conda.sh && torchrun --rdzv-backend=c10d --rdzv_endpoint localhost:0 --nnodes=1 --nproc_per_node=2 -m main ++name=EXP_mamba_Double dataset=pubtabnet ++dataset.root_dir="/home/lxj/download/mini_pubtabnet" model/model/backbone=imgcnn ++model.model.encoder.nlayer=4 ++model.model.decoder.nlayer=4 ++model.model.backbone.backbone._target_=torchvision.models.resnet18 ++model.model.backbone.output_channels=512 trainer/train/optimizer=adamw ++trainer.train.batch_size=16 ++trainer.valid.batch_size=16 ++trainer.mode="train"
```

Our pretrained model path is ./Mamba_Trigger/experiments/model/best.pt.



## test

```
export HYDRA_FULL_ERROR=1 CUDA_VISIBLE_DEVICES=0,1 && cd src && source $(conda info --base)/etc/profile.d/conda.sh && conda activate adp && torchrun --rdzv-backend=c10d --rdzv_endpoint localhost:0 --nnodes=1 --nproc_per_node=2 -m main ++name=EXP_mamba_Double dataset=pubtabnet ++dataset.root_dir="/rxhui/lxj/download/PubTableNet/pubtabnet" model/model/backbone=imgcnn ++model.model.encoder.nlayer=4 ++model.model.decoder.nlayer=4 ++model.model.backbone.backbone._target_=torchvision.models.resnet18 ++model.model.backbone.output_channels=512 trainer/train/optimizer=adamw ++trainer.train.batch_size=32 ++trainer.valid.batch_size=8 ++trainer.mode="test" ++trainer.test.model=/home/lxj/project/TSR/conv+Transformer_Transformer_Trigger/experiments/EXP_mamba_Double/model/best.pt
```

Score:

- TEDS：

```
cd src &&python -m utils.teds -f "/home/lxj/project/TSR/conv+Transformer_Transformer_Trigger/experiments/EXP_mamba_Double/html_table_result.json" -s 
```

- Map：Change the root_path refering to the generated json file in ./TSR/Mamba_Trigger/GetResult/GetMap.py and run it.

```
python ./TSR/Mamba_Trigger/GetResult/GetMap.py
```



## Pretrained Model

put into:
experiments/model/best.pt

