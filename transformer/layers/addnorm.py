import torch
import torch.nn as nn
from typing import Optional

# 导入全局配置
try:
    from config import TransformerConfig
except ImportError:
    from dataclasses import dataclass
    
    @dataclass
    class TransformerConfig:
        d_model: int = 512
        dropout: float = 0.1


class AddNorm(nn.Module):
    """
    残差连接 + 层归一化 (Add & Norm)
    
    数学公式：
    LayerNorm(x + Sublayer(x))
    
    其中 Sublayer 可以是：
    - Multi-Head Attention
    - FeedForward Network
    
    结构说明：
    ---------
    输入 x → Sublayer(x) → Dropout → Add (x + Sublayer(x)) → LayerNorm → 输出
    
    维度变化：
    ---------
    输入: (batch_size, seq_len, d_model)
    输出: (batch_size, seq_len, d_model)  # 形状保持不变
    """
    
    def __init__(self, config: Optional[TransformerConfig] = None):
        """
        初始化 AddNorm 模块
        
        参数说明：
        ----------
        config : TransformerConfig, optional
            配置对象，包含以下关键参数：
            - d_model: 模型维度（默认 512）
            - dropout: Dropout 概率（默认 0.1）
        """
        super(AddNorm, self).__init__()
        
        # ========== 加载配置 ==========
        self.config = config if config is not None else TransformerConfig()
        
        # ========== 从配置中提取超参数 ==========
        self.d_model = self.config.d_model
        self.dropout_rate = self.config.dropout
        
        # ========== Dropout ==========
        # 在残差连接之前应用，对子层的输出进行正则化
        self.dropout = nn.Dropout(self.dropout_rate)
        
        # ========== 层归一化 ==========
        # LayerNorm 对最后一个维度（d_model）进行归一化
        # eps: 防止除以零的小常数
        # elementwise_affine=True: 学习缩放和平移参数
        self.layer_norm = nn.LayerNorm(self.d_model, eps=1e-6)
    
    def forward(self, x, sublayer_output):
        """
        前向传播：执行 Add & Norm 操作
        
        参数说明：
        ----------
        x : torch.Tensor
            原始输入（残差连接的跳过部分）
            形状: (batch_size, seq_len, d_model)
            
            参数含义：
            - batch_size: 批次大小
            - seq_len: 序列长度
            - d_model: 模型维度
        
        sublayer_output : torch.Tensor
            子层（如 Attention 或 FeedForward）的输出
            形状: (batch_size, seq_len, d_model)
            必须与 x 的形状相同
        
        返回：
        ------
        output : torch.Tensor
            归一化后的输出，形状与输入相同
            形状: (batch_size, seq_len, d_model)
        
        计算过程详解：
        -------------
        步骤 1: Dropout(sublayer_output)
          输入: (batch_size, seq_len, d_model)
          操作: 随机置零部分元素（训练时）
          输出: (batch_size, seq_len, d_model)
          
        步骤 2: x + Dropout(sublayer_output)
          输入 1: (batch_size, seq_len, d_model)  # 原始输入
          输入 2: (batch_size, seq_len, d_model)  # 子层输出（dropout 后）
          操作: 逐元素相加（残差连接）
          输出: (batch_size, seq_len, d_model)
          
        步骤 3: LayerNorm(x + Dropout(sublayer_output))
          输入: (batch_size, seq_len, d_model)
          操作: 对最后一个维度（d_model）进行归一化
                对每个样本、每个位置独立计算均值和方差
          输出: (batch_size, seq_len, d_model)
        
          
        """
        
        # ===== 第1步：对子层输出应用 Dropout =====
        # sublayer_output: (batch_size, seq_len, d_model)
        # dropout_output: (batch_size, seq_len, d_model)
        sublayer_output = self.dropout(sublayer_output)
        
        # ===== 第2步：残差连接（逐元素相加）=====
        # x: (batch_size, seq_len, d_model)
        # sublayer_output: (batch_size, seq_len, d_model)
        # residual: (batch_size, seq_len, d_model)
        residual = x + sublayer_output
        
        # ===== 第3步：层归一化 =====
        # residual: (batch_size, seq_len, d_model)
        # 对最后一个维度（d_model）进行归一化
        # output: (batch_size, seq_len, d_model)
        output = self.layer_norm(residual)
        
        return output
