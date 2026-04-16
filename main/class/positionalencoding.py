import torch
import torch.nn as nn
import math
from typing import Optional

# 导入全局配置
try:
    from config import TransformerConfig
except ImportError:
    # 如果 config.py 不存在，提供一个简单的默认配置类
    from dataclasses import dataclass
    
    @dataclass
    class TransformerConfig:
        d_model: int = 512
        num_heads: int = 8
        dropout: float = 0.1
        use_rope: bool = False
        max_len: int = 5000


class PositionalEncoding(nn.Module):
    
    def __init__(self, config: Optional[TransformerConfig] = None):
        super(PositionalEncoding, self).__init__()
        
        # ========== 加载配置 ==========
        self.config = config if config is not None else TransformerConfig()
        self.d_model = self.config.d_model
        self.dropout_rate = self.config.dropout
        self.max_len = self.config.max_len
        
        # ========== Dropout 层 ==========
        self.dropout = nn.Dropout(self.dropout_rate)
        
        # ========== 创建位置编码矩阵 ==========
        # pe: 位置编码矩阵，形状 (max_len, d_model)
        pe = torch.zeros(self.max_len, self.d_model)
        
        # position: 位置索引，形状 (max_len, 1)
        # 例如 max_len=5: [[0], [1], [2], [3], [4]]
        position = torch.arange(0, self.max_len, dtype=torch.float).unsqueeze(1)
        
        # div_term: 除数项，形状 (d_model/2,)
        # 计算公式：exp(arange(0, d_model, 2) * (-log(10000.0) / d_model))
        # 等价于：1 / 10000^(2i/d_model)
        # 
        # 维度变化详解：
        # torch.arange(0, d_model, 2): 生成 [0, 2, 4, ..., d_model-2]
        #   形状: (d_model/2,)
        #   例如 d_model=8: [0, 2, 4, 6]
        #
        # -math.log(10000.0) / d_model: 标量
        #   例如 d_model=8: -9.21 / 8 = -1.15
        #
        # 乘法（广播）: (d_model/2,) × scalar = (d_model/2,)
        #   例如: [0, 2, 4, 6] × (-1.15) = [0, -2.3, -4.6, -6.9]
        #
        # exp(): 对每个元素求指数
        #   例如: [e^0, e^(-2.3), e^(-4.6), e^(-6.9)]
        #       = [1.0, 0.1, 0.01, 0.001]
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float) * 
            (-math.log(10000.0) / self.d_model)
        )
        
        # 计算正弦和余弦位置编码
        # position * div_term: 外积（广播）
        #   position: (max_len, 1)
        #   div_term: (d_model/2,)
        #   结果: (max_len, d_model/2)
        #
        # 数值示例（max_len=3, d_model=4）:
        # position = [[0], [1], [2]]
        # div_term = [1.0, 0.01]
        #
        # position * div_term = [[0*1.0, 0*0.01],     [[0,    0   ],
        #                       [1*1.0, 1*0.01],   =   [1.0,  0.01],
        #                       [2*1.0, 2*0.01]]       [2.0,  0.02]]
        #
        # pe[:, 0::2]: 偶数列（0, 2, 4, ...）
        # pe[:, 1::2]: 奇数列（1, 3, 5, ...）
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度用 sin
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度用 cos
        
        # 增加 batch 维度
        # pe: (max_len, d_model) → (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        
        # 注册为 buffer，不参与梯度更新，但会随模型移动到正确设备
        self.register_buffer("pe", pe)
    
    def forward(self, x):
        """
        - x: 添加位置编码后的张量，形状 (batch_size, seq_len, d_model)
        
        维度变化详解：
        -------------
        Step 1: 切片位置编码
        self.pe[:, :x.size(1), :]
        self.pe: (1, max_len, d_model)
        x.size(1): seq_len
        结果: (1, seq_len, d_model)
        
        Step 2: 广播相加
        x: (batch_size, seq_len, d_model)
        self.pe[:, :seq_len, :]: (1, seq_len, d_model)
        结果: (batch_size, seq_len, d_model)
        
        广播规则：
        - 第0维：batch_size vs 1 → 广播为 batch_size
        - 第1维：seq_len vs seq_len → 保持不变
        - 第2维：d_model vs d_model → 保持不变
        
        """
        # 将位置编码添加到输入（广播机制）
        x = x + self.pe[:, :x.size(1), :]
        
        # 应用 Dropout
        return self.dropout(x)

