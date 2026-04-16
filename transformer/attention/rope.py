"""
RoPE (Rotary Positional Embedding) 旋转位置编码

使用全局配置：
    from config.transformer_config import TransformerConfig
    
    config = TransformerConfig(d_model=512, use_rope=True)
    rope = RoPEPositionalEncoding(config)
"""

import torch
import torch.nn as nn
import math
from typing import Optional

# 导入全局配置
try:
    from config.transformer_config import TransformerConfig
except ImportError:
    from dataclasses import dataclass
    @dataclass
    class TransformerConfig:
        d_model: int = 512
        num_heads: int = 8
        dropout: float = 0.1
        use_rope: bool = False
        max_len: int = 5000


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class RoPEPositionalEncoding(nn.Module):
    """
    RoPE (Rotary Positional Embedding) 旋转位置编码
    
    核心思想：
    - 通过旋转向量来注入位置信息，而不是直接相加
    - 保持相对位置关系：两个向量的内积只依赖它们的相对距离
    - 具有良好的外推性：可以处理比训练时更长的序列
    
    数学公式：
    ---------
    对于向量中的每一对维度 (x_{2i}, x_{2i+1})，在位置 m 的旋转是：
    
    ┌ x'_{2i}   ┐   ┌ cos(m·ω_i)  -sin(m·ω_i) ┐ ┌ x_{2i}   ┐
    │           │ = │                           │ │          │
    └ x'_{2i+1} ┘   └ sin(m·ω_i)   cos(m·ω_i) ┘ └ x_{2i+1} ┘
    
    展开：
    x'_{2i}   = x_{2i} · cos(m·ω_i) - x_{2i+1} · sin(m·ω_i)
    x'_{2i+1} = x_{2i} · sin(m·ω_i) + x_{2i+1} · cos(m·ω_i)
    
    其中 ω_i = 1 / 10000^(2i/d_model)
    
    参数说明：
    - config: TransformerConfig 配置对象
              如果不提供，则使用默认配置
    """
    
    def __init__(self, config: Optional[TransformerConfig] = None):
        super().__init__()
        
        # ========== 加载配置 ==========
        self.config = config if config is not None else TransformerConfig()
        self.d_model = self.config.d_model
        
        # ========== 计算频率 ==========
        # inv_freq: 1 / 10000^(2i/d_model)，形状 (d_model/2,)
        # 这是一个递减的序列，前面的维度频率高，后面的维度频率低
        # 例如 d_model=4 时：[1/10000^0, 1/10000^(2/4)] = [1.0, 0.01]
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.d_model, 2).float() / self.d_model))
        
        # 注册为 buffer，不参与梯度更新，但会随模型移动到正确设备
        self.register_buffer("inv_freq", inv_freq)
    
    def forward(self, seq_len, device=None):
        """
        生成 RoPE 的 sin 和 cos
        
        参数说明：
        - seq_len: 序列长度，例如 20
        - device: 设备，如果为 None 则使用 inv_freq 的设备
        
        返回：
        - sin: 正弦值，形状 (seq_len, d_model/2)
        - cos: 余弦值，形状 (seq_len, d_model/2)
        
        维度变化详解：
        -------------
        Step 1: 生成位置索引
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        形状: (seq_len,)
        例如 seq_len=3: [0, 1, 2]
        
        Step 2: 计算外积（所有位置和所有维度的角度）
        freqs = torch.outer(positions, self.inv_freq)
        positions: (seq_len,) = (3,)
        inv_freq:  (d_model/2,) = (2,)  # 假设 d_model=4
        freqs:     (seq_len, d_model/2) = (3, 2)
        
        Step 3: 计算 sin 和 cos
        sin = freqs.sin()
        cos = freqs.cos()
        形状都是: (seq_len, d_model/2)
        

        """
        if device is None:
            device = self.inv_freq.device
        
        # 生成位置索引: 0, 1, 2, ..., seq_len-1
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        
        # 计算外积：每个位置 × 每个频率
        # 结果: (seq_len, d_model/2)
        freqs = torch.outer(positions, self.inv_freq)
        
        # 计算 sin 和 cos
        sin = freqs.sin()  # 形状: (seq_len, d_model/2)
        cos = freqs.cos()  # 形状: (seq_len, d_model/2)
        
        return sin, cos
    
    @staticmethod
    def apply_rope(x, sin, cos):
        """
        对输入 x 应用 RoPE 旋转
        
        参数说明：
        - x: 输入张量，形状 (B, N, C)
             B: batch_size，批次大小
             N: seq_len，序列长度
             C: d_model，模型维度
        
        - sin: 正弦值，形状 (N, C/2)
               N: seq_len，序列长度
               C/2: d_model/2，因为每对维度共用一个角度
        
        - cos: 余弦值，形状 (N, C/2)
        
        返回：
        - x_rotated: 旋转后的张量，形状 (B, N, C)
        
        维度变化详解：
        -------------
        Step 1: 拆分奇偶维度
        x1 = x[..., ::2]   # 偶数维度: [x_0, x_2, x_4, ...]
                             形状: (B, N, C/2)
        x2 = x[..., 1::2]  # 奇数维度: [x_1, x_3, x_5, ...]
                             形状: (B, N, C/2)
        
        
        Step 2: 应用旋转公式
        对于每一对 (x1[i], x2[i])，使用相同的 sin[i] 和 cos[i]:
        
        out1[i] = x1[i] * cos[i] - x2[i] * sin[i]  # 偶数维度的旋转结果
        out2[i] = x1[i] * sin[i] + x2[i] * cos[i]  # 奇数维度的旋转结果
        
        这是标准的二维旋转公式：
        ┌ out1[i] ┐   ┌ cos[i]  -sin[i] ┐ ┌ x1[i] ┐
        │         │ = │                  │ │       │
        └ out2[i] ┘   └ sin[i]   cos[i] ┘ └ x2[i] ┘
        
        由于广播机制：
        x1: (B, N, C/2)
        sin: (N, C/2) → 自动广播为 (B, N, C/2)
        cos: (N, C/2) → 自动广播为 (B, N, C/2)
        
        out1 = x1 * cos - x2 * sin  # 形状: (B, N, C/2)
        out2 = x1 * sin + x2 * cos  # 形状: (B, N, C/2)
        
        Step 3: 合并结果
        x_rotated = torch.cat([out1, out2], dim=-1)
        out1: (B, N, C/2)
        out2: (B, N, C/2)
        x_rotated: (B, N, C)
        
        最终结果的维度顺序：
        [out1[0], out2[0], out1[1], out2[1], ...]
        = [x'_0, x'_1, x'_2, x'_3, ...]
        """
        # 拆成偶数和奇数维
        x1 = x[..., ::2]   # 偶数维度: [x_0, x_2, x_4, ...]，形状 (B, N, C/2)
        x2 = x[..., 1::2]  # 奇数维度: [x_1, x_3, x_5, ...]，形状 (B, N, C/2)
        
        # 旋转：每对 (x1[i], x2[i]) 使用相同的 sin[i] 和 cos[i]
        # sin 和 cos 的形状是 (N, C/2)，可以直接广播到 (B, N, C/2)
        out1 = x1 * cos - x2 * sin  # 偶数维度的旋转结果，形状 (B, N, C/2)
        out2 = x1 * sin + x2 * cos  # 奇数维度的旋转结果，形状 (B, N, C/2)
        
        # 交替合并：[out1[0], out2[0], out1[1], out2[1], ...]
        # 这样保证输出向量的维度顺序正确
        x_rotated = torch.cat([out1, out2], dim=-1)  # 形状: (B, N, C)
        
        return x_rotated
