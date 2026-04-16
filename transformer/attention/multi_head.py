import torch
import torch.nn as nn
import torch.nn.functional as F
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


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制 (Multi-Head Attention)
    
    数学公式：
    ---------
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W_O
    where head_i = Attention(QW_Q^i, KW_K^i, VW_V^i)
    
    维度变化：
    ---------
    输入: (batch_size, seq_len, d_model)
    输出: (batch_size, seq_len, d_model)
    """
    
    def __init__(self, config: Optional[TransformerConfig] = None):
        super(MultiHeadAttention, self).__init__()
        
        # ========== 加载配置 ==========
        # 如果没有提供配置，使用默认配置
        self.config = config if config is not None else TransformerConfig()
        
        # ========== 从配置中提取超参数 ==========
        self.d_model = self.config.d_model         
        self.num_heads = self.config.num_heads      
        self.d_k = self.d_model // self.num_heads   
        self.use_rope = self.config.use_rope       
        self.dropout_rate = self.config.dropout     
        
        
        # ========== 线性变换层（4个） ==========
        # W_q, W_k, W_v: 将输入投影到 Q, K, V 空间
        # 输入形状: (batch_size, seq_len, d_model)
        # 输出形状: (batch_size, seq_len, d_model)
        self.W_q = nn.Linear(self.d_model, self.d_model)  # Query 投影矩阵
        self.W_k = nn.Linear(self.d_model, self.d_model)  # Key 投影矩阵
        self.W_v = nn.Linear(self.d_model, self.d_model)  # Value 投影矩阵
        
        # W_o: 将多头拼接后的结果再次投影
        # 输入形状: (batch_size, seq_len, d_model)
        # 输出形状: (batch_size, seq_len, d_model)
        self.W_o = nn.Linear(self.d_model, self.d_model)  # Output 投影矩阵
        
        # ========== Dropout ==========
        self.dropout = nn.Dropout(self.dropout_rate)
        
        # ========== RoPE 位置编码 ==========
        if self.use_rope:
            try:
                from .rope import RoPEPositionalEncoding
                self.rope = RoPEPositionalEncoding(self.config)
            except (ImportError, AttributeError) as e:
                print(f"Warning: RoPEPositionalEncoding 加载失败: {e}，禁用 RoPE")
                self.use_rope = False
    
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        
        数学公式：
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
        
        参数说明：
        - Q: Query 矩阵，形状 (batch_size, num_heads, seq_len_q, d_k)
             batch_size: 批次大小
             num_heads: 注意力头数
             seq_len_q: Query 序列长度
             d_k: 每个头的维度
        
        - K: Key 矩阵，形状 (batch_size, num_heads, seq_len_k, d_k)
             seq_len_k: Key 序列长度
        
        - V: Value 矩阵，形状 (batch_size, num_heads, seq_len_v, d_k)
             seq_len_v: Value 序列长度
        
        - mask: 可选的掩码矩阵
             形状可能是：
             - (batch_size, 1, 1, seq_len_k): 填充掩码
             - (batch_size, 1, seq_len_q, seq_len_k):  lookahead 掩码
             值为 1 表示保留,0 表示遮蔽
        
        返回：
        - output: 注意力输出，形状 (batch_size, num_heads, seq_len_q, d_k)
        - attention_weights: 注意力权重，形状 (batch_size, num_heads, seq_len_q, seq_len_k)
        """
        
        # ===== 第1步：计算 Q 和 K 的点积分数 =====
        # Q: (batch_size, num_heads, seq_len_q, d_k)
        # K.transpose(-2, -1): (batch_size, num_heads, d_k, seq_len_k)
        #   transpose(-2, -1) 交换最后两个维度
        # scores: (batch_size, num_heads, seq_len_q, seq_len_k)
        #   矩阵乘法: (..., seq_len_q, d_k) × (..., d_k, seq_len_k) = (..., seq_len_q, seq_len_k)
        scores = torch.matmul(Q, K.transpose(-2, -1))  # 形状: (B, H, seq_len_q, seq_len_k)
        scores = scores / math.sqrt(self.d_k)
        
        # ===== 第2步：应用掩码（如果有） =====
        if mask is not None:
            # mask: (batch_size, 1, seq_len_q, seq_len_k) 或 (batch_size, 1, 1, seq_len_k)
            # 将 mask 中为 0 的位置填充为一个极小的负数（-1e9）
            # 这样在 softmax 后这些位置的概率接近 0
            # scores: (batch_size, num_heads, seq_len_q, seq_len_k)
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # ===== 第3步：Softmax 归一化 =====

        attention_weights = F.softmax(scores, dim=-1)#注意力得分表
        
        # 应用 Dropout（正则化）
        # attention_weights: (batch_size, num_heads, seq_len_q, seq_len_k)
        attention_weights = self.dropout(attention_weights)
        
        # ===== 第4步：加权求和 =====
        # attention_weights: (batch_size, num_heads, seq_len_q, seq_len_k)
        # V: (batch_size, num_heads, seq_len_v, d_k)
        # output: (batch_size, num_heads, seq_len_q, d_k)
        output = torch.matmul(attention_weights, V)
        
        return output, attention_weights
    
    def forward(self, query, key, value, mask=None):
        """
        前向传播
        
        参数说明：
        - query: Query 输入，形状 (batch_size, seq_len_q, d_model)
  
        
        - key: Key 输入，形状 (batch_size, seq_len_k, d_model)

        
        - value: Value 输入，形状 (batch_size, seq_len_v, d_model)

        
        - mask: 可选的掩码，形状可能是：
                - (batch_size, 1, 1, seq_len_k): 填充掩码
                - (batch_size, 1, seq_len_q, seq_len_k): lookahead 掩码
        
        返回：
        - output: 注意力输出，形状 (batch_size, seq_len_q, d_model)
        - attention_weights: 注意力权重，形状 (batch_size, num_heads, seq_len_q, seq_len_k)
        """
        
        batch_size = query.size(0)  # 获取批次大小
        seq_len_q = query.size(1)   # Query 序列长度
        seq_len_k = key.size(1)     # Key 序列长度
        seq_len_v = value.size(1)
        # ==================== 第1步：线性变换 ====================
        # 将 Q, K, V 分别通过线性层投影
        # 输入: (batch_size, seq_len, d_model)
        # 输出: (batch_size, seq_len, d_model)
        Q = self.W_q(query)  # 形状: (B, L_q, d_model)
        K = self.W_k(key)    # 形状: (B, L_k, d_model)
        V = self.W_v(value)  # 形状: (B, L_v, d_model)
        
        # ==================== 第2步：重塑为多头 ====================
        # 将最后一个维度 d_model 拆分为 (num_heads, d_k)
        # 然后调整维度顺序，使 num_heads 成为第二个维度
        # 交换第1维和第2维，使 num_heads 在前
        Q = Q.view(batch_size, seq_len_q, self.num_heads, self.d_k).transpose(1, 2)
        # Q 最终形状: (batch_size, num_heads, seq_len_q, d_k)

        
        K = K.view(batch_size, seq_len_k, self.num_heads, self.d_k).transpose(1, 2)
        # K 最终形状: (batch_size, num_heads, seq_len_k, d_k)

        
        V = V.view(batch_size, seq_len_v, self.num_heads, self.d_k).transpose(1, 2)
        # V 最终形状: (batch_size, num_heads, seq_len_v, d_k)

        
        # ==================== 第3步：应用 RoPE（如果使用） ====================
        if self.use_rope and hasattr(self, 'rope'):
            # 生成 RoPE 的 sin 和 cos
            # sin, cos: (seq_len_q, d_model/2) 或 (seq_len_k, d_model/2)
            sin_q, cos_q = self.rope(seq_len_q, query.device)
            sin_k, cos_k = self.rope(seq_len_k, key.device)
            
            # 应用 RoPE 到 Q 和 K
            # 注意：RoPE 只对 Q 和 K 应用，不对 V 应用
            # Q, K: (batch_size, num_heads, seq_len, d_k)
            # 需要 reshape 为 (batch_size*seq_len, num_heads*d_k) 才能应用
            # 但我们的 apply_rope 支持 (B, N, C) 形状
            
            # 先转置回 (B, L, H, d_k)，应用 RoPE，再转置回来
            Q = Q.transpose(1, 2)  # (B, L_q, H, d_k)
            K = K.transpose(1, 2)  # (B, L_k, H, d_k)
            
            # 应用 RoPE
            # 需要将 sin/cos 从 (L, d_model/2) 调整为 (L, d_k)
            # 因为每个头只处理 d_k 维，而 d_k = d_model / num_heads
            # 所以我们取前 d_k 个维度
            sin_q_head = sin_q[:, :self.d_k].unsqueeze(0)  # (1, L_q, d_k)
            cos_q_head = cos_q[:, :self.d_k].unsqueeze(0)  # (1, L_q, d_k)
            sin_k_head = sin_k[:, :self.d_k].unsqueeze(0)  # (1, L_k, d_k)
            cos_k_head = cos_k[:, :self.d_k].unsqueeze(0)  # (1, L_k, d_k)
            
            Q = self.rope.apply_rope(Q, sin_q_head, cos_q_head)  # (B, L_q, H, d_k)
            K = self.rope.apply_rope(K, sin_k_head, cos_k_head)  # (B, L_k, H, d_k)
            
            # 转置回 (B, H, L, d_k)
            Q = Q.transpose(1, 2)  # (B, H, L_q, d_k)
            K = K.transpose(1, 2)  # (B, H, L_k, d_k)
        
        # ==================== 第4步：计算注意力 ====================
        # 调用缩放点积注意力
        # Q: (B, H, L_q, d_k), K: (B, H, L_k, d_k), V: (B, H, L_v, d_k)
        # attention_output: (B, H, L_q, d_k)
        # attention_weights: (B, H, L_q, L_k)
        attention_output, attention_weights = self.scaled_dot_product_attention(
            Q, K, V, mask
        )
        
        # ==================== 第5步：拼接多头输出 ====================
        # attention_output: (batch_size, num_heads, seq_len_q, d_k)
        # .transpose(1, 2): 从 (B, H, L_q, d_k) 变为 (B, L_q, Head, d_k)
        # .contiguous(): 确保内存连续（view 之前必须）
        # .view(batch_size, -1, self.d_model): 
        #   从 (B, L_q, H, d_k) 变为 (B, L_q, d_model)
        attention_output = attention_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        # 最终形状: (batch_size, seq_len_q, d_model)
        
        # ==================== 第6步：最终线性变换 ====================
        # 将拼接后的结果再次投影
        # 输入: (batch_size, seq_len_q, d_model)
        # 输出: (batch_size, seq_len_q, d_model)
        output = self.W_o(attention_output)
        
        return output, attention_weights
