import torch
import torch.nn as nn
from typing import Optional

# 导入全局配置
try:
    from config.transformer_config import TransformerConfig
except ImportError:
    from dataclasses import dataclass
    
    @dataclass
    class TransformerConfig:
        d_model: int = 512
        d_ff: int = 2048
        dropout: float = 0.1
