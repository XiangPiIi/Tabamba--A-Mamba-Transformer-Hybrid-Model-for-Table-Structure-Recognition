import torch
from torch import Tensor, nn

from src.model.components import (
    ImgCnnBackbone,
    ImgLinearBackbone,
    ImgConvStemBackbone,
    Encoder,
    Decoder,
    PositionEmbedding,
    TokenEmbedding,
)
#from manbaout import mambaout_femto

"""
image encoder + transformer encoder & decoder
image transformer encoder + text transformer decoder
"""
def pad_tensor_to_256(tensor):
    # 获取原始张量的大小
    current_size = tensor.size(0)
    
    # 如果维度不足256，则补齐
    if current_size < 256:
        # 计算需要补充的行数
        padding_size = 256 - current_size
        
        # 创建一个大小为 (padding_size, tensor.size(1)) 的零张量
        padding = torch.zeros(padding_size, tensor.size(1), device=tensor.device)
        
        # 将补齐的零张量与原始张量拼接
        tensor = torch.cat([tensor, padding], dim=0)
    
    return tensor

class EncoderDecoder(nn.Module):
    """Image encoder + Table structure decoder"""

    def __init__(
        self,
        backbone: nn.Module,
        encoder: nn.Module,
        share_decoder: nn.Module,
        decoder: nn.Module,
        boxdecoder:nn.Module,
        vocab_size: int,
        d_model: int,
        padding_idx: int,
        max_seq_len: int,
        dropout: float,
    ):
        super().__init__()

        #self.backbone = backbone
        self.encoder = encoder
        self.decoder = decoder
        self.share_decoder = share_decoder
        self.boxdecoder = boxdecoder
        self.token_embed = TokenEmbedding(
            vocab_size=vocab_size, d_model=d_model, padding_idx=padding_idx
        )
        self.pos_embed = PositionEmbedding(
            max_seq_len=max_seq_len, d_model=d_model, dropout=dropout
        )

        #self.norm = torch.nn.LayerNorm(512)
        self.generator = nn.Linear(d_model, vocab_size)
        self.generator_box = nn.Linear(d_model, 4)
        self.sigmoid = nn.Sigmoid()  # 添加 Sigmoid 激活函数

    def init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)

    def encode(self, src: Tensor) -> Tensor:
        #src_feature = self.backbone(src)
        
        src = self.encoder(src)
        src = self.pos_embed(src)
        return src

    def decode(
        self, memory: Tensor, tgt: Tensor, tgt_mask: Tensor, tgt_padding_mask: Tensor,
        box_mask: Tensor,box_padding_mask: Tensor) -> Tensor:
        #找出tgt对应的[]坐标位置（注意这个地方加了<start>的）
        indices = torch.nonzero(tgt == 32, as_tuple=False)
        #tgt和输出差一个，所以要减一
        indices[:,1] -= 1
        tgt_feature = self.pos_embed(self.token_embed(tgt))

        tgt_feature = self.share_decoder(tgt_feature, memory, tgt_mask, tgt_padding_mask)
        tgt = self.decoder(tgt_feature, memory, tgt_mask, tgt_padding_mask)


        # 提取每个 batch 中值为 32 的 token
        result = []
        for b in range(tgt.size(0)):
            # 找到当前 batch 的所有匹配下标
            batch_indices = indices[indices[:, 0] == b][:, 1]  # 获取属于当前 batch 的长度维度下标
            tokens = tgt[b, batch_indices]  # 提取对应的 token
            tokens = pad_tensor_to_256(tokens)
            result.append(tokens)
        # 已经处理了
        box_tgt = torch.stack(result,dim = 0)
        # box_tgt = self.boxdecoder(box_tgt,memory,None,box_padding_mask)
        return tgt,box_tgt
    def decode_test(
        self, memory: Tensor, tgt: Tensor, tgt_mask: Tensor, tgt_padding_mask: Tensor) -> Tensor:
        tgt_feature = self.pos_embed(self.token_embed(tgt))
        tgt_feature = self.share_decoder(tgt_feature, memory, tgt_mask, tgt_padding_mask)
        tgt = self.decoder(tgt_feature, memory, tgt_mask, tgt_padding_mask)

        return tgt
    
    def decode_test_box(
        self, memory: Tensor, box_tgt: Tensor) -> Tensor:
        box_tgt = self.boxdecoder(box_tgt,memory,None,None)
        box_tgt = self.sigmoid(self.generator_box(box_tgt))
        return box_tgt

    def forward(
        self, src: Tensor, tgt: Tensor, tgt_mask: Tensor, tgt_padding_mask: Tensor,
        box_mask: Tensor,box_padding_mask: Tensor
    ) -> Tensor:
        memory = self.encode(src)
        tgt,box_tgt = self.decode(memory, tgt, tgt_mask, tgt_padding_mask,box_mask,box_padding_mask)
        # box_tgt = self.sigmoid(self.generator_box(box_tgt))
        tgt = self.generator(tgt)

        return {"structure":tgt,"box":box_tgt}
