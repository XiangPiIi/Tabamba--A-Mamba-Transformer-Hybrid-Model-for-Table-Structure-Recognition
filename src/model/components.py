from typing import Union, Callable, Optional,Tuple
import math
import torch
from torch import nn, Tensor
from torchvision.ops.misc import Conv2dNormActivation
from mamba_ssm import Mamba
import torch.nn as nn
from .Vmamba import SS2D,VSSBlock

from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_, DropPath
from timm.models.registry import register_model


class StemLayer(nn.Module):
    r""" Code modified from InternImage:
        https://github.com/OpenGVLab/InternImage
    """

    def __init__(self,
                 in_channels=3,
                 out_channels=96,
                 act_layer=nn.GELU,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels,
                               out_channels // 2,
                               kernel_size=3,
                               stride=2,
                               padding=1)
        self.norm1 = norm_layer(out_channels // 2)
        self.act = act_layer()
        self.conv2 = nn.Conv2d(out_channels // 2,
                               out_channels,
                               kernel_size=3,
                               stride=2,
                               padding=1)
        self.norm2 = norm_layer(out_channels)

    def forward(self, x):
        x = self.conv1(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm1(x)
        x = x.permute(0, 3, 1, 2)
        x = self.act(x)
        x = self.conv2(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm2(x)
        return x


class DownsampleLayer(nn.Module):
    r""" Code modified from InternImage:
        https://github.com/OpenGVLab/InternImage
    """
    def __init__(self, in_channels=96, out_channels=198, norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()
        self.conv = nn.Conv2d(in_channels,
                              out_channels,
                              kernel_size=3,
                              stride=2,
                              padding=1)
        self.norm = norm_layer(out_channels)

    def forward(self, x):
        x = self.conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x = self.norm(x)
        return x


class GatedCNNBlock(nn.Module):
    r""" Our implementation of Gated CNN Block: https://arxiv.org/pdf/1612.08083
    Args: 
        conv_ratio: control the number of channels to conduct depthwise convolution.
            Conduct convolution on partial channels can improve paraitcal efficiency.
            The idea of partical channels is from ShuffleNet V2 (https://arxiv.org/abs/1807.11164) and 
            also used by InceptionNeXt (https://arxiv.org/abs/2303.16900) and FasterNet (https://arxiv.org/abs/2303.03667)
    """
    def __init__(self, dim, expension_ratio=8/3, kernel_size=7, conv_ratio=1.0,
                 norm_layer=partial(nn.LayerNorm,eps=1e-6), 
                 act_layer=nn.GELU,
                 drop_path=0.,
                 **kwargs):
        super().__init__()
        self.norm = norm_layer(dim)
        hidden = int(expension_ratio * dim)
        self.fc1 = nn.Linear(dim, hidden * 2)
        self.act = act_layer()
        conv_channels = int(conv_ratio * dim)
        self.split_indices = (hidden, hidden - conv_channels, conv_channels)
        self.conv = nn.Conv2d(conv_channels, conv_channels, kernel_size=kernel_size, padding=kernel_size//2, groups=conv_channels)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        shortcut = x # [B, H, W, C]
        x = self.norm(x)
        g, i, c = torch.split(self.fc1(x), self.split_indices, dim=-1)
        c = c.permute(0, 3, 1, 2) # [B, H, W, C] -> [B, C, H, W]
        c = self.conv(c)
        c = c.permute(0, 2, 3, 1) # [B, C, H, W] -> [B, H, W, C]
        x = self.fc2(self.act(g) * torch.cat((i, c), dim=-1))
        x = self.drop_path(x)
        return x + shortcut




class MambaOut(nn.Module):
    r""" MetaFormer
        A PyTorch impl of : `MetaFormer Baselines for Vision`  -
          https://arxiv.org/abs/2210.13452

    Args:
        in_chans (int): Number of input image channels. Default: 3.
        num_classes (int): Number of classes for classification head. Default: 1000.
        depths (list or tuple): Number of blocks at each stage. Default: [3, 3, 9, 3].
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 576].
        downsample_layers: (list or tuple): Downsampling layers before each stage.
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        output_norm: norm before classifier head. Default: partial(nn.LayerNorm, eps=1e-6).
        head_fn: classification head. Default: nn.Linear.
        head_dropout (float): dropout for MLP classifier. Default: 0.
    """
    def __init__(self, in_chans=3, 
                 depths=[3, 3, 9, 3],
                 dims=[96, 192, 384, 576],
                 downsample_layers= [StemLayer] + [DownsampleLayer] * 2,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6),
                 act_layer=nn.GELU,
                 conv_ratio=1.0,
                 kernel_size=7,
                 drop_path_rate=0.,
                 output_norm=partial(nn.LayerNorm, eps=1e-6), 
                 head_dropout=0.0, 
                 **kwargs,
                 ):
        super().__init__()

        if not isinstance(depths, (list, tuple)):
            depths = [depths] # it means the model has only one stage
        if not isinstance(dims, (list, tuple)):
            dims = [dims]

        num_stage = len(depths)
        self.num_stage = num_stage

        if not isinstance(downsample_layers, (list, tuple)):
            downsample_layers = [downsample_layers] * num_stage
        down_dims = [in_chans] + dims
        self.downsample_layers = nn.ModuleList(
            [downsample_layers[i](down_dims[i], down_dims[i+1]) for i in range(num_stage)]
        )

        dp_rates=[x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.stages = nn.ModuleList()
        cur = 0
        for i in range(num_stage):
            stage = nn.Sequential(
                *[GatedCNNBlock(dim=dims[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                kernel_size=kernel_size,
                conv_ratio=conv_ratio,
                drop_path=dp_rates[cur + j],
                ) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'norm'}

    def forward_features(self, x):
        for i in range(self.num_stage):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        B ,W ,H ,C = x.shape
        x = x.view(B ,W *H ,C)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        return x



###############################################################################
# a series of MambaOut models
def mambaout_femto(pretrained=False, path = None):
    model = MambaOut(
        depths=[3, 3, 4],
        dims=[128, 256, 512])
    if pretrained and path:
        state_dict = torch.load(
            path, map_location="cpu")
        model.load_state_dict(state_dict)
    return model


class MambaModel(nn.Module):
    def __init__(self, d_model ,n_layers):
        """Full Mamba model."""
        super().__init__()
        self.n_layers = n_layers
        self.d_model = d_model
        self.layers = nn.ModuleList([Mamba(
        # This module uses roughly 3 * expand * d_model^2 parameters
        d_model= self.d_model, # Model dimension d_model
        d_state=16,  # SSM state expansion factor
        d_conv=4,    # Local convolution width
        expand=2,    # Block expansion factor
        ) for _ in range(self.n_layers)])


    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
class ImgCnnBackbone(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        output_channels: int,
        d_model: int,
        drop_layer: Tuple = None,
    ) -> None:
        super().__init__()

        self.net = mambaout_femto()

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ImgCnnBackbone2(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        output_channels: int,
        d_model: int,
        drop_layer: Tuple = None,
    ) -> None:
        super().__init__()

        # drop layers for classification & maxpooling for higher feature resolution
        layers = list(backbone.children())
        nlayer = len(layers)
        keep_layer = set([i for i in range(nlayer)]) - set(drop_layer)
        backbone = [layers[i] for i in keep_layer]
        self.backbone = nn.Sequential(*backbone)
        self.proj = nn.Linear(output_channels, d_model)
        self.channels = output_channels

    def forward(self, x: Tensor) -> Tensor:
        x = self.backbone(x)
        x = x.flatten(start_dim=-2).transpose(1, 2)
        assert x.shape[-1] == self.channels, "Image channels size mismatch."
        x = self.proj(x)
        return x

class ImgLinearBackbone(nn.Module):
    def __init__(
        self,
        d_model: int,
        patch_size: int,
    ) -> None:
        super().__init__()

        self.conv_proj = nn.Conv2d(
            3, out_channels=d_model, kernel_size=patch_size, stride=patch_size
        )
        self.d_model = d_model

        self.init_weight()

    def init_weight(self):
        fan_in = (
            self.conv_proj.in_channels
            * self.conv_proj.kernel_size[0]
            * self.conv_proj.kernel_size[1]
        )
        nn.init.trunc_normal_(self.conv_proj.weight, std=math.sqrt(1 / fan_in))
        if self.conv_proj.bias is not None:
            nn.init.zeros_(self.conv_proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_proj(x)
        x = x.flatten(start_dim=-2).transpose(1, 2)
        return x

class ImgConvStemBackbone(nn.Module):
    def __init__(
        self,
        d_model: int,
        downsample_factor: int,
        output_channels: int,
        kernel_size: int,
    ) -> None:
        super().__init__()

        assert downsample_factor % 2 == 0
        assert output_channels % (downsample_factor // 2) == 0
        input_channels = output_channels // (downsample_factor // 2)

        layers = [
            Conv2dNormActivation(
                3, input_channels, kernel_size=kernel_size, stride=2, padding=1
            )
        ]

        while input_channels != output_channels:
            layers.append(
                Conv2dNormActivation(
                    input_channels,
                    input_channels * 2,
                    kernel_size=kernel_size,
                    stride=2,
                    padding=1,
                )
            )
            input_channels = input_channels * 2

        layers.append(nn.Conv2d(output_channels, d_model, kernel_size=1))

        self.conv_stem = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_stem(x)
        return x

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-8):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d_model))
        
    def forward(self, x):
        # 计算最后一维的均方根
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.scale

from typing import Union, Callable, Optional
import torch.nn.functional as F
import torch.nn as nn
import torch
from mamba_ssm import Mamba

from torch import Tensor
from torch.nn import *

def _get_activation_fn(activation: str) -> Callable[[Tensor], Tensor]:
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu

    raise RuntimeError(f"activation should be relu/gelu, not {activation}")
class MyTransformerDecoderLayer(nn.Module):
    __constants__ = ['norm_first']

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
                 layer_norm_eps: float = 1e-5, batch_first: bool = False, norm_first: bool = False,
                 bias: bool = True, device=None, dtype=None) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        # self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first,
        #                                     bias=bias, **factory_kwargs)
        self.myself_attn=Mamba(d_model)
        self.multihead_attn = MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first,
                                                 bias=bias, **factory_kwargs)
        # Implementation of Feedforward model
        self.linear1 = Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)

        self.norm_first = norm_first
        self.norm1 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.norm2 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.norm3 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.dropout3 = Dropout(dropout)

        # Legacy string support for activation function.
        if isinstance(activation, str):
            self.activation = _get_activation_fn(activation)
        else:
            self.activation = activation

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = F.relu
        super().__setstate__(state)

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        tgt_is_causal: bool = False,
        memory_is_causal: bool = False,
    ) -> Tensor:

        x = tgt

        x = self.norm1(x + self._sa_block(x, tgt_mask, tgt_key_padding_mask, tgt_is_causal))
        x = self.norm2(x + self._mha_block(x, memory, memory_mask, memory_key_padding_mask, memory_is_causal))
        x = self.norm3(x + self._ff_block(x))

        return x

    # self-attention block
    def _sa_block(self, x: Tensor,
                  attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor], is_causal: bool = False) -> Tensor:
        x = self.myself_attn(x)
        return self.dropout1(x)

    # multihead attention block
    def _mha_block(self, x: Tensor, mem: Tensor,
                   attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor], is_causal: bool = False) -> Tensor:
        x = self.multihead_attn(x, mem, mem,
                                attn_mask=attn_mask,
                                key_padding_mask=key_padding_mask,
                                is_causal=is_causal,
                                need_weights=False)[0]
        return self.dropout2(x)

    # feed forward block
    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout3(x)


#利用卷积下采样
class DownsampleLayer(nn.Module):
    def __init__(self, in_channels=512,out_channels=512):
        super().__init__()
        layers = [Conv2dNormActivation(in_channels, out_channels, kernel_size=3, stride=2, padding=1)]
        self.downsample = nn.Sequential(*layers)
    def forward(self, x):
        x = x.permute(0,3,2,1)
        x = self.downsample(x)
        x = x.permute(0,2,3,1)
        return x
class StageVmamba(nn.Module):
    def __init__(
        self,
        blocks = [2,2]
    ) -> None:
        super().__init__()

        self.conv_stem = ImgConvStemBackbone(d_model = 256,
            downsample_factor = 8,
            output_channels = 512,
            kernel_size = 5)
        vss = []
        #stage1
        for _ in range(blocks[0]):
            vss.append(VSSBlock(hidden_dim=256,forward_type="v0"))
        vss.append(DownsampleLayer(in_channels=256))
        #stage2
        for _ in range(blocks[1]):
            vss.append(VSSBlock(hidden_dim=512,forward_type="v0"))
        self.vss_blocks = nn.Sequential(*vss)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_stem(x)
        x = x.permute(0,2,3,1)
        x = self.vss_blocks(x)
        b,h,w,c = x.shape
        x = x.view(b,w *h,c)
        return x
class Encoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float,
        activation: str,
        norm_first: bool,
        nlayer: int,
        ff_ratio: int = 4,
    ) -> None:
        super().__init__()
        # self.RMSnorm=RMSNorm(d_model=d_model)
        # self.encoder_forword_col = MambaModel(d_model=d_model,n_layers= nlayer // 2)
        # self.encoder_backword_col = MambaModel(d_model=d_model,n_layers= nlayer // 2)
        # self.encoder_forword_row = MambaModel(d_model=d_model,n_layers= nlayer // 2)
        # self.encoder_backword_row = MambaModel(d_model=d_model,n_layers= nlayer // 2)        
        # mySS2DBlock=SS2D(d_model=d_model,forward_type="v0")
        self.stageVmamba=StageVmamba()
        # self.MambaDense1=nn.Linear(d_model,2048)
        # self.MambaActive=nn.ReLU()
        # self.MambaDense2=nn.Linear(2048,d_model)
        # self.MambaDropout=nn.Dropout(0.1)
        # self.MambaLayerNorm = nn.LayerNorm(d_model)
        # self.Transformer_layer = nn.TransformerEncoderLayer(
        #     d_model,
        #     nhead=nhead,
        #     dim_feedforward=ff_ratio * d_model,
        #     dropout=dropout,
        #     activation=activation,
        #     batch_first=True,
        #     norm_first=norm_first,
        # )
        # self.Transfomrer_Layernorm=nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        # x=self.RMSnorm(x)
        #VisionMamba
        x=self.stageVmamba(x)

        # residual=x

        # D2x = x.view(B, W,H, C) #还原为2维
        # D2x = D2x.permute(0, 2, 1, 3) #转置
        # D2x = D2x.reshape(B, W * H, C) #按照竖行遍历的 -- 2

        # reversed_x = torch.flip(x, [1]) #行转置向量 -- 3
        # reversed_xD2 = torch.flip(D2x, [1]) #按照竖反序遍历的 -- 4

        # #x ， D2x ， reversed_x ，reversed_xD2
        # x = self.encoder_forword_col(x)
        # D2x = self.encoder_backword_col(D2x)
        # reversed_x = self.encoder_forword_row(reversed_x)
        # reversed_xD2 = self.encoder_backword_row(reversed_xD2)

        # x = x.view(B, W,H, C)
        # reversed_x = torch.flip(reversed_x, [1]).view(B, W , H, C)
        # D2x = D2x.view(B, 28,28, C).permute(0, 2, 1, 3)
        # reversed_xD2 = torch.flip(reversed_xD2, [1]).view(B, 28,28, C).permute(0, 2, 1, 3)
        
        # x = x + reversed_x + D2x + reversed_xD2
        # del reversed_x , D2x ,reversed_xD2
        # x = x.view(B, W  * H, C)
        # x+=residual
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float,
        activation: str,
        norm_first: bool,
        nlayer: int,
        ff_ratio: int = 4,
    ) -> None:
        super().__init__()
        # decoder_layer = nn.TransformerDecoderLayer(
        #     d_model,
        #     nhead,
        #     dim_feedforward=ff_ratio * d_model,
        #     dropout=dropout,
        #     activation=activation,
        #     batch_first=True,
        #     norm_first=norm_first,
        # )
        # self.decoder_layers = nn.TransformerDecoder(decoder_layer, nlayer)
        # print("Decoder nhead:" + str(nhead) + " ffd:" + str(ff_ratio * d_model))
        self.RmsNorm=RMSNorm(d_model)
        self.decoder_layers = nn.ModuleList(MyTransformerDecoderLayer(d_model,nhead,dim_feedforward=ff_ratio * d_model,dropout=dropout,batch_first=True) for _ in range(2))

    def forward(
        self, x: Tensor, memory: Tensor, tgt_mask: Tensor, tgt_padding_mask: Tensor
    ) -> Tensor:
        # x = self.decoder(
        #     x, memory, tgt_mask=tgt_mask, tgt_key_padding_mask=tgt_padding_mask
        # )
        x=self.RmsNorm(x)
        for layer in self.decoder_layers:
            x=layer(x,memory)
        return x


class PositionEmbedding(nn.Module):
    def __init__(self, max_seq_len: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        # assume x is batch first
        out = self.embedding(torch.arange(x.shape[1], device=x.device))
        return self.dropout(out + x)


class TokenEmbedding(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        padding_idx: int,
    ) -> None:
        super().__init__()
        assert vocab_size > 0
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)

    def forward(self, x: Tensor) -> Tensor:
        return self.embedding(x)
