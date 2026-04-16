import torch
import torch.nn as nn
from typing import Optional

# 导入已实现的模块
from ..attention.multi_head import MultiHeadAttention
from ..layers.feed_forward import FeedForward
from ..layers.add_norm import AddNorm

# 导入全局配置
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
        max_len: int = 5000


class DecoderLayer(nn.Module):
    """
    Transformer 解码器单层
    
    架构说明：
    ---------
    输入 x（目标序列的嵌入表示）
      ↓
    ┌──────────────────────────────────┐
    │ Masked Multi-Head Self-Attention │ ← 防止看到未来位置
    └──────────────────────────────────┘
      ↓
    Add & Norm (残差连接 + 层归一化)
      ↓
    ┌──────────────────────────────┐
    │ Multi-Head Cross-Attention   │ ← 关注编码器的输出
    └──────────────────────────────┘
      ↓
    Add & Norm (残差连接 + 层归一化)
      ↓
    ┌─────────────────────────────┐
    │ Position-wise FeedForward   │ ← 非线性变换
    └─────────────────────────────┘
      ↓
    Add & Norm (残差连接 + 层归一化)
      ↓
    输出
    
    与 EncoderLayer 的关键区别：
    -------------------------
    1. 第一个注意力是 Masked Self-Attention（使用前瞻掩码）
    2. 增加了 Cross-Attention（Q来自解码器，K,V来自编码器）
    3. 共有 3 个子层（EncoderLayer 只有 2 个）
    
    数学公式：
    ---------
    子层 1: x' = LayerNorm(x + MaskedMultiHeadAttention(x, x, x, look-ahead-mask))
    子层 2: x'' = LayerNorm(x' + MultiHeadAttention(x', enc_output, enc_output, padding-mask))
    子层 3: output = LayerNorm(x'' + FeedForward(x''))
    
    维度变化：
    ---------
    输入: (batch_size, tgt_len, d_model)
    输出: (batch_size, tgt_len, d_model)
    """
