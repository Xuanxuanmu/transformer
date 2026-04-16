import torch
import torch.nn as nn
from typing import Optional
from MultiHeadAttention import MultiHeadAttention
from FeedForward import FeedForward
from addnorm import AddNorm

try:
    from config import TransformerConfig
except ImportError:
    from dataclasses import dataclass
    

class EncoderLayer(nn.Module):
    """
    Transformer 编码器单层
    
    架构说明：
    ---------
    输入 x
      ↓
    ┌─────────────────────────────┐
    │ Multi-Head Self-Attention   │
    └─────────────────────────────┘
      ↓
    Add & Norm (残差连接 + 层归一化)
      ↓
    ┌─────────────────────────────┐
    │ Position-wise FeedForward   │ 
    └─────────────────────────────┘
      ↓
    Add & Norm (残差连接 + 层归一化)
      ↓
    输出
    
    数学公式：
    ---------
    子层 1: x' = LayerNorm(x + MultiHeadAttention(x, x, x))
    子层 2: output = LayerNorm(x' + FeedForward(x'))
    
    """
    
    def __init__(self, config: Optional[TransformerConfig] = None):
        """
        初始化编码器单层
        
        参数说明：
        ----------
        config : TransformerConfig, optional
            配置对象，包含以下关键参数：
            - d_model: 模型维度（默认 512）
            - num_heads: 注意力头数（默认 8）
            - d_ff: 前馈网络中间层维度（默认 2048）
            - dropout: Dropout 概率（默认 0.1）
            - use_rope: 是否使用 RoPE 位置编码（默认 False）
        """
        super(EncoderLayer, self).__init__()        
        self.config = config if config is not None else TransformerConfig()      
        self.self_attention = MultiHeadAttention(self.config)
        self.feed_forward = FeedForward(self.config)       
        self.add_norm_1 = AddNorm(self.config)
        self.add_norm_2 = AddNorm(self.config)
    
    def forward(self, x, mask=None):
        """
        编码器单层的前向传播
        
        参数说明：
        ----------
        x : torch.Tensor
            输入张量，通常是 Embedding + Positional Encoding 的结果
            形状: (batch_size, seq_len, d_model)
            
            参数含义：
            - batch_size: 批次大小
            - seq_len: 序列长度
            - d_model: 模型维度（embedding 维度）
        
        mask : torch.Tensor, optional
            可选的掩码矩阵，用于遮蔽 padding 位置
            形状: (batch_size, 1, 1, seq_len) 或 (batch_size, 1, seq_len, seq_len)
            值为 1 表示保留，0 表示遮蔽
            
            如果为 None，则不使用掩码
        
        """
        attn_output, attention_weights = self.self_attention(
            query=x,    # Q = x
            key=x,      # K = x
            value=x,    # V = x
            mask=mask   # 可选的掩码
            ) 
        x = self.add_norm_1(x, attn_output)
        ff_output = self.feed_forward(x)  
        output = self.add_norm_2(x, ff_output)
        return output


class Encoder(nn.Module):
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
