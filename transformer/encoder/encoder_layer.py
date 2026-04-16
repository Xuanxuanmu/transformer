import torch
import torch.nn as nn
from typing import Optional
from ..attention.multi_head import MultiHeadAttention
from ..layers.feed_forward import FeedForward
from ..layers.add_norm import AddNorm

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
    
    维度变化：
    ---------
    输入: (batch_size, seq_len, d_model)
    输出: (batch_size, seq_len, d_model)
    """
