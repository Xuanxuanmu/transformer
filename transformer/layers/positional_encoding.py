import torch
import torch.nn as nn
import math
from typing import Optional

# 导入全局配置
try:
    from config.transformer_config import TransformerConfig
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
