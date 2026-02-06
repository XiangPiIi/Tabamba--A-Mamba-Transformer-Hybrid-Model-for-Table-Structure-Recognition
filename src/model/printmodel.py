from torch.nn import *
import torch
import torch.nn as nn
from mamba_ssm import Mamba
from components import mambaout_femto
import os
import sys
from Vmamba import VSSM
sys.path.append("./")
# from . import Vmamba
# from Vmamba import VSSBlock

# 定义 MultiheadAttention 层
embed_dim = 512  # 嵌入维度
num_heads = 8    # 多头数量
# multihead_attn = nn.MultiheadAttention(embed_dim, num_heads)
# encoder_layer = Mamba(
#         # This module uses roughly 3 * expand * d_model^2 parameters
#         d_model= 512, # Model dimension d_model
#         d_state=16,  # SSM state expansion factor
#         d_conv=4,    # Local convolution width
#         expand=2,    # Block expansion factor
#         )
# SS2DBlock=VSSBlock(hidden_dim=512,forward_type="v0")
net = VSSM(ssm_ratio=1.0)
# 计算总参数大小
total_params = sum(p.numel() for p in net.parameters())/ 1_000_000
# encoder_layer = nn.TransformerEncoderLayer(
#             d_model,
#             nhead=nhead,
#             dim_feedforward=ff_ratio * d_model,
#             dropout=dropout,
#             activation=activation,
#             batch_first=True,
#             norm_first=norm_first,
#         )
print(f"Total parameters in MultiheadAttention: {total_params:.2f}M")