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
        d_ff: int = 2048
        dropout: float = 0.1


class FeedForward(nn.Module):
    """
    位置级前馈神经网络 (Position-wise Feed-Forward Network)
    
    数学公式：
    FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
    或者使用其他激活函数：FFN(x) = GELU(xW_1 + b_1)W_2 + b_2
    
    结构说明：
    ---------
    Linear(d_model -> d_ff) → Activation → Dropout → Linear(d_ff -> d_model) → Dropout
    
    维度变化过程：
    ------------
    输入: (batch_size, seq_len, d_model)
         ↓ Linear 1 (d_model → d_ff)
    中间: (batch_size, seq_len, d_ff)
         ↓ Activation + Dropout
    中间: (batch_size, seq_len, d_ff)
         ↓ Linear 2 (d_ff → d_model)
    输出: (batch_size, seq_len, d_model)
    
    关键特性：
    ---------
    - "Position-wise" 意味着对序列中的每个位置独立应用相同的 FFN
    - 两个线性层之间使用激活函数（ReLU/GELU）引入非线性
    - 扩展维度 (d_model → d_ff) 再压缩回原维度，增强表达能力
    """
    
    def __init__(self, config: Optional[TransformerConfig] = None):
        """
        初始化前馈神经网络
        
        参数说明：
        ----------
        config : TransformerConfig, optional
            配置对象，包含以下关键参数：
            - d_model: 输入/输出维度（默认 512）
            - d_ff: 中间层扩展维度（默认 2048，通常是 d_model 的 4 倍）
            - dropout: Dropout 概率（默认 0.1）
        """
        super(FeedForward, self).__init__()
        
        # ========== 加载配置 ==========
        self.config = config if config is not None else TransformerConfig()
        
        # ========== 从配置中提取超参数 ==========
        self.d_model = self.config.d_model   # 输入/输出维度
        self.d_ff = self.config.d_ff         # 中间层扩展维度
        self.dropout_rate = self.config.dropout
        
        # ========== 第一层线性变换：d_model → d_ff ==========
        # 作用：将输入投影到更高维空间，增强表达能力
        # 输入形状: (batch_size, seq_len, d_model)
        # 输出形状: (batch_size, seq_len, d_ff)
        self.linear_1 = nn.Linear(self.d_model, self.d_ff)
        
        # ========== 激活函数 ==========
        # GELU: Gaussian Error Linear Unit，在 Transformer 模型中表现更好
        # 也可以替换为 ReLU、SiLU 等其他激活函数
        self.activation = nn.GELU()
        
        # ========== Dropout（正则化）==========
        # 防止过拟合，在激活函数后和最终输出前应用
        self.dropout = nn.Dropout(self.dropout_rate)
        
        # ========== 第二层线性变换：d_ff → d_model ==========
        # 作用：将高维表示投影回原始维度
        # 输入形状: (batch_size, seq_len, d_ff)
        # 输出形状: (batch_size, seq_len, d_model)
        self.linear_2 = nn.Linear(self.d_ff, self.d_model)
    
    def forward(self, x):
        """
        前向传播
        
        参数说明：
        ----------
        x : torch.Tensor
            输入张量，通常是 Multi-Head Attention 的输出
            形状: (batch_size, seq_len, d_model)
            
            参数含义：
            - batch_size: 批次大小
            - seq_len: 序列长度
            - d_model: 模型维度（embedding 维度）
        
        返回：
        ------
        output : torch.Tensor
            前馈网络输出，形状与输入相同
            形状: (batch_size, seq_len, d_model)
        
        维度变化详解：
        -------------
        步骤 1: x → linear_1
          输入: (batch_size, seq_len, d_model)
          权重: (d_model, d_ff)
          计算: x @ W_1^T + b_1
          输出: (batch_size, seq_len, d_ff)
          
        步骤 2: activation
          输入: (batch_size, seq_len, d_ff)
          操作: ReLU(x) = max(0, x)
          输出: (batch_size, seq_len, d_ff)
          
        步骤 3: dropout
          输入: (batch_size, seq_len, d_ff)
          操作: 随机置零部分元素（训练时）
          输出: (batch_size, seq_len, d_ff)
          
        步骤 4: linear_2
          输入: (batch_size, seq_len, d_ff)
          权重: (d_ff, d_model)
          计算: x @ W_2^T + b_2
          输出: (batch_size, seq_len, d_model)
          
        步骤 5: dropout
          输入: (batch_size, seq_len, d_model)
          操作: 随机置零部分元素（训练时）
          输出: (batch_size, seq_len, d_model)
        """
        
        # ===== 第1步：升维线性变换 =====
        # x: (batch_size, seq_len, d_model)
        # linear_1.weight: (d_ff, d_model)
        # output: (batch_size, seq_len, d_ff)
        x = self.linear_1(x)
        
        # ===== 第2步：激活函数（引入非线性）=====
        # 对每个元素应用 ReLU: max(0, x)
        # 形状不变: (batch_size, seq_len, d_ff)
        x = self.activation(x)
        
        # ===== 第3步：Dropout（正则化）=====
        # 训练时随机将部分元素置为 0，防止过拟合
        # 形状不变: (batch_size, seq_len, d_ff)
        x = self.dropout(x)
        
        # ===== 第4步：降维线性变换 =====
        # x: (batch_size, seq_len, d_ff)
        # linear_2.weight: (d_model, d_ff)
        # output: (batch_size, seq_len, d_model)
        x = self.linear_2(x)
        
        # ===== 第5步：最终 Dropout =====
        # 形状不变: (batch_size, seq_len, d_model)
        output = self.dropout(x)
        
        return output
