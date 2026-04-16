import torch
import torch.nn as nn
from typing import Optional
from .encoder_layer import EncoderLayer

try:
    from config.transformer_config import TransformerConfig
except ImportError:
    from dataclasses import dataclass
    
    @dataclass
    class TransformerConfig:
        d_model: int = 512
        num_heads: int = 8
        num_layers: int = 6
        d_ff: int = 2048
        dropout: float = 0.1
        use_rope: bool = False


class Encoder(nn.Module):
    """
    Transformer 完整编码器
    
    由 N 个 EncoderLayer 堆叠而成
    
    维度变化：
    ---------
    输入: (batch_size, seq_len, d_model)
    输出: (batch_size, seq_len, d_model)
    """
    def __init__(self, config: Optional[TransformerConfig] = None):
        super(Encoder, self).__init__()
        self.config = config if config is not None else TransformerConfig()
        self.num_layers = self.config.num_layers  # 编码器层数
        self.layers = nn.ModuleList([EncoderLayer(self.config) for _ in range(self.num_layers)])
        self.dropout = nn.Dropout(self.config.dropout)
    def forward(self, x, mask=None):
        """
        参数说明：
        ----------
        x : torch.Tensor
            输入张量，通常是 Embedding + Positional Encoding 的结果
            形状: (batch_size, seq_len, d_model)
            
            参数含义：
            - batch_size: 批次大小
            - seq_len: 源语言序列长度
            - d_model: 模型维度（embedding 维度）
        
        mask : torch.Tensor, optional
            可选的掩码矩阵，用于遮蔽 padding 位置
            形状: (batch_size, 1, 1, seq_len)
            值为 1 表示保留，0 表示遮蔽
            
            如果为 None，则不使用掩码        
        """
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, mask)#self.layers = nn.ModuleList([EncoderLayer(self.config) for _ in range(self.num_layers)])
        output = x
        
        return output
