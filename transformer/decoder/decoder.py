import torch
import torch.nn as nn
from typing import Optional
from .decoder_layer import DecoderLayer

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


class Decoder(nn.Module):
    """
    Transformer 完整解码器
    
    由 N 个 DecoderLayer 堆叠而成
    
    维度变化：
    ---------
    输入: (batch_size, tgt_len, d_model)
    输出: (batch_size, tgt_len, d_model)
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
