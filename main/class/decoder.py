import torch
import torch.nn as nn
from typing import Optional

# 导入已实现的模块
from MultiHeadAttention import MultiHeadAttention
from FeedForward import FeedForward
from addnorm import AddNorm

# 导入全局配置
try:
    from config import TransformerConfig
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
    输出: (batch_size, tgt_len, d_model)  # 形状保持不变
    """
    
    def __init__(self, config: Optional[TransformerConfig] = None):
        """
        初始化解码器单层
        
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
        super(DecoderLayer, self).__init__()
        
        # ========== 加载配置 ==========
        self.config = config if config is not None else TransformerConfig()
        
        # ========== 子层 1: Masked Multi-Head Self-Attention ==========
        # 自注意力：Q=K=V=x（目标序列自身）
        # 使用前瞻掩码防止看到未来位置
        self.masked_self_attention = MultiHeadAttention(self.config)
        
        # ========== 子层 2: Multi-Head Cross-Attention ==========
        # 交叉注意力：Q=x（解码器），K=V=enc_output（编码器输出）
        # 让解码器关注源语言序列的相关信息
        self.cross_attention = MultiHeadAttention(self.config)
        
        # ========== 子层 3: Position-wise FeedForward ==========
        self.feed_forward = FeedForward(self.config)
        
        # ========== Add & Norm 模块（3个）==========
        self.add_norm_1 = AddNorm(self.config)  # 用于 Masked Self-Attention
        self.add_norm_2 = AddNorm(self.config)  # 用于 Cross-Attention
        self.add_norm_3 = AddNorm(self.config)  # 用于 FeedForward
    
    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        """
        解码器单层的前向传播
        
        参数说明：
        ----------
        x : torch.Tensor
            解码器输入，通常是目标序列的 Embedding + Positional Encoding
            形状: (batch_size, tgt_len, d_model)
            
            参数含义：
            - batch_size: 批次大小
            - tgt_len: 目标序列长度
            - d_model: 模型维度
        
        enc_output : torch.Tensor
            编码器的输出（源语言的上下文感知表示）
            形状: (batch_size, src_len, d_model)
            
            参数含义：
            - src_len: 源语言序列长度
        
        src_mask : torch.Tensor, optional
            源语言的填充掩码（用于 Cross-Attention）
            形状: (batch_size, 1, 1, src_len)
            值为 1 表示保留，0 表示遮蔽
            
            如果为 None，则不使用掩码
        
        tgt_mask : torch.Tensor, optional
            目标语言的组合掩码（填充掩码 + 前瞻掩码）
            形状: (batch_size, 1, tgt_len, tgt_len)
            值为 1 表示保留，0 表示遮蔽
            
            如果为 None，则不使用掩码
        
        返回：
        ------
        output : torch.Tensor
            解码器单层输出，形状与输入相同
            形状: (batch_size, tgt_len, d_model)
        
        计算流程详解：
        -------------
        步骤 1: Masked Self-Attention
          输入: Q=K=V=x (B, L_tgt, d_model)
          掩码: tgt_mask (B, 1, L_tgt, L_tgt)
          输出: attn_output (B, L_tgt, d_model)
          
          作用：让每个位置只能看到自己及之前的位置
          
        步骤 2: Add & Norm（第1次）
          输入 1: x (B, L_tgt, d_model)
          输入 2: attn_output (B, L_tgt, d_model)
          输出: x (B, L_tgt, d_model)
          
        步骤 3: Cross-Attention
          输入: Q=x (B, L_tgt, d_model)
                K=V=enc_output (B, L_src, d_model)
          掩码: src_mask (B, 1, 1, L_src)
          输出: cross_attn_output (B, L_tgt, d_model)
          
          作用：让解码器关注源语言序列的相关信息
          
        步骤 4: Add & Norm（第2次）
          输入 1: x (B, L_tgt, d_model)
          输入 2: cross_attn_output (B, L_tgt, d_model)
          输出: x (B, L_tgt, d_model)
          
        步骤 5: FeedForward
          输入: x (B, L_tgt, d_model)
          输出: ff_output (B, L_tgt, d_model)
          
        步骤 6: Add & Norm（第3次）
          输入 1: x (B, L_tgt, d_model)
          输入 2: ff_output (B, L_tgt, d_model)
          输出: output (B, L_tgt, d_model)
        
        数值示例：
        ---------
        假设 batch_size=2, src_len=8, tgt_len=6, d_model=512
        
        输入:
          x: (2, 6, 512)         # 目标序列 "I love AI" 的嵌入
          enc_output: (2, 8, 512) # 源序列 "我爱人工智能" 的编码
        
        步骤 1: Masked Self-Attention
          Q=K=V=x: (2, 6, 512)
          tgt_mask: (2, 1, 6, 6)  # 下三角矩阵 + 填充掩码
          attn_output: (2, 6, 512)
          
          注意力模式：
          位置0: 只能关注位置0
          位置1: 只能关注位置0-1
          位置2: 只能关注位置0-2
          ...
          
        步骤 2: Add & Norm
          x = LayerNorm(x + Dropout(attn_output))
          x: (2, 6, 512)
        
        步骤 3: Cross-Attention
          Q=x: (2, 6, 512)           # 解码器的当前状态
          K=V=enc_output: (2, 8, 512) # 编码器的输出
          src_mask: (2, 1, 1, 8)      # 源语言的填充掩码
          cross_attn_output: (2, 6, 512)
          
          注意力模式：
          解码器位置0 可以关注编码器所有位置（除了padding）
          解码器位置1 可以关注编码器所有位置（除了padding）
          ...
          
          这实现了"翻译对齐"：
          - "I" 可能关注 "我"
          - "love" 可能关注 "爱"
          - "AI" 可能关注 "人工智能"
        
        步骤 4: Add & Norm
          x = LayerNorm(x + Dropout(cross_attn_output))
          x: (2, 6, 512)
        
        步骤 5: FeedForward
          ff_output = FFN(x)
          ff_output: (2, 6, 512)
        
        步骤 6: Add & Norm
          output = LayerNorm(x + Dropout(ff_output))
          output: (2, 6, 512)
        """
        
        # ==================== 子层 1: Masked Multi-Head Self-Attention ====================
        # 自注意力：Q=K=V=x（目标序列自身）
        # x: (batch_size, tgt_len, d_model)
        # attn_output: (batch_size, tgt_len, d_model)
        # attention_weights: (batch_size, num_heads, tgt_len, tgt_len)
        attn_output, _ = self.masked_self_attention(
            query=x,      # Q = x
            key=x,        # K = x
            value=x,      # V = x
            mask=tgt_mask # 使用目标语言的掩码（包含前瞻掩码）
        )
        
        # Add & Norm（第1次）
        # x: (batch_size, tgt_len, d_model)
        # attn_output: (batch_size, tgt_len, d_model)
        # 输出: (batch_size, tgt_len, d_model)
        x = self.add_norm_1(x, attn_output)
        
        # ==================== 子层 2: Multi-Head Cross-Attention ====================
        # 交叉注意力：Q=x（解码器），K=V=enc_output（编码器）
        # x: (batch_size, tgt_len, d_model)
        # enc_output: (batch_size, src_len, d_model)
        # cross_attn_output: (batch_size, tgt_len, d_model)
        # attention_weights: (batch_size, num_heads, tgt_len, src_len)
        cross_attn_output, _ = self.cross_attention(
            query=x,          # Q = 解码器的当前状态
            key=enc_output,   # K = 编码器的输出
            value=enc_output, # V = 编码器的输出
            mask=src_mask     # 使用源语言的填充掩码
        )
        
        # Add & Norm（第2次）
        # x: (batch_size, tgt_len, d_model)
        # cross_attn_output: (batch_size, tgt_len, d_model)
        # 输出: (batch_size, tgt_len, d_model)
        x = self.add_norm_2(x, cross_attn_output)
        
        # ==================== 子层 3: Position-wise FeedForward ====================
        # 前馈神经网络：对每个位置独立变换
        # x: (batch_size, tgt_len, d_model)
        # ff_output: (batch_size, tgt_len, d_model)
        ff_output = self.feed_forward(x)
        
        # Add & Norm（第3次）
        # x: (batch_size, tgt_len, d_model)
        # ff_output: (batch_size, tgt_len, d_model)
        # 输出: (batch_size, tgt_len, d_model)
        output = self.add_norm_3(x, ff_output)
        
        return output


class Decoder(nn.Module):
    """
    Transformer 完整解码器
    
    架构说明：
    ---------
    由 N 个 DecoderLayer 堆叠而成
    
    输入 → [DecoderLayer_1] → [DecoderLayer_2] → ... → [DecoderLayer_N] → 输出
    
    每一层的输出作为下一层的输入，形成深层网络
    
    数学公式：
    ---------
    h_0 = Target Embedding + Positional Encoding
    h_i = DecoderLayer_i(h_{i-1}, enc_output), for i = 1, 2, ..., N
    Output = h_N
    
    维度变化：
    ---------
    输入: (batch_size, tgt_len, d_model)
    输出: (batch_size, tgt_len, d_model)  # 形状保持不变
    """
    
    def __init__(self, config: Optional[TransformerConfig] = None):
        """
        初始化完整解码器
        
        参数说明：
        ----------
        config : TransformerConfig, optional
            配置对象，包含以下关键参数：
            - d_model: 模型维度（默认 512）
            - num_heads: 注意力头数（默认 8）
            - num_layers: 解码器层数（默认 6）
            - d_ff: 前馈网络中间层维度（默认 2048）
            - dropout: Dropout 概率（默认 0.1）
            - use_rope: 是否使用 RoPE 位置编码（默认 False）
        """
        super(Decoder, self).__init__()
        
        # ========== 加载配置 ==========
        self.config = config if config is not None else TransformerConfig()
        
        # ========== 从配置中提取超参数 ==========
        self.num_layers = self.config.num_layers  # 解码器层数
        
        # ========== 堆叠 N 个 DecoderLayer ==========
        # 使用 ModuleList 确保 PyTorch 正确管理参数
        self.layers = nn.ModuleList([
            DecoderLayer(self.config)  # 创建 N 个相同的 DecoderLayer
            for _ in range(self.num_layers)
        ])
        
        # ========== Dropout（应用于整个解码器输出）==========
        self.dropout = nn.Dropout(self.config.dropout)
    
    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        """
        解码器的前向传播
        
        参数说明：
        ----------
        x : torch.Tensor
            解码器输入，通常是目标序列的 Embedding + Positional Encoding
            形状: (batch_size, tgt_len, d_model)
            
            参数含义：
            - batch_size: 批次大小
            - tgt_len: 目标序列长度
            - d_model: 模型维度
        
        enc_output : torch.Tensor
            编码器的输出
            形状: (batch_size, src_len, d_model)
            
            参数含义：
            - src_len: 源语言序列长度
        
        src_mask : torch.Tensor, optional
            源语言的填充掩码
            形状: (batch_size, 1, 1, src_len)
            
            如果为 None，则不使用掩码
        
        tgt_mask : torch.Tensor, optional
            目标语言的组合掩码（填充掩码 + 前瞻掩码）
            形状: (batch_size, 1, tgt_len, tgt_len)
            
            如果为 None，则不使用掩码
        
        返回：
        ------
        output : torch.Tensor
            解码器最终输出，形状与输入相同
            形状: (batch_size, tgt_len, d_model)
            
            这个输出将用于最终的词汇表投影
        
        计算流程详解：
        -------------
        步骤 1: 输入 Dropout
          输入: x (B, L_tgt, d_model)
          操作: 随机置零部分元素（训练时）
          输出: x (B, L_tgt, d_model)
        
        步骤 2: 逐层通过 DecoderLayer
          for i in range(num_layers):
            输入: x (B, L_tgt, d_model)
            计算: x = DecoderLayer_i(x, enc_output, src_mask, tgt_mask)
            输出: x (B, L_tgt, d_model)
          
          每一层都会增强目标的语义表示，并关注源语言信息
        
        步骤 3: 最终输出
          输出: x (B, L_tgt, d_model)
        
        数值示例：
        ---------
        假设 batch_size=2, src_len=8, tgt_len=6, d_model=512, num_layers=6
        
        输入:
          x: (2, 6, 512)         # 目标序列嵌入
          enc_output: (2, 8, 512) # 编码器输出
        
        步骤 1: Dropout
          x: (2, 6, 512)
        
        步骤 2: 逐层处理
          Layer 1: x = DecoderLayer_1(x, enc_output, src_mask, tgt_mask)
                   → (2, 6, 512)
          Layer 2: x = DecoderLayer_2(x, enc_output, src_mask, tgt_mask)
                   → (2, 6, 512)
          ...
          Layer 6: x = DecoderLayer_6(x, enc_output, src_mask, tgt_mask)
                   → (2, 6, 512)
        
        步骤 3: 输出
          output: (2, 6, 512)
        
        深层网络的直观理解：
        -------------------
        Layer 1-2: 学习基本的词对应关系
        Layer 3-4: 学习短语级别的翻译模式
        Layer 5-6: 学习句子级别的结构和语义
        """
        
        # ===== 第1步：输入 Dropout =====
        # x: (batch_size, tgt_len, d_model)
        x = self.dropout(x)
        
        # ===== 第2步：逐层通过 DecoderLayer =====
        # 遍历所有解码器层
        for layer in self.layers:
            # layer: DecoderLayer
            # x: (batch_size, tgt_len, d_model)
            # enc_output: (batch_size, src_len, d_model)
            # 输出: (batch_size, tgt_len, d_model)
            x = layer(x, enc_output, src_mask, tgt_mask)
            # 每一层的输出作为下一层的输入
        
        # ===== 第3步：返回最终输出 =====
        # x: (batch_size, tgt_len, d_model)
        output = x
        
        return output
