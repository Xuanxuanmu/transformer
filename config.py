
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TransformerConfig:
    """
    Transformer 模型的全局配置类
    
    包含所有常用的超参数，提供合理的默认值（基于原始 Transformer 论文）
    
    属性说明：
    ==========
    
    模型架构参数：
    -------------
    d_model : int
        模型的隐藏层维度（embedding 维度）
        默认值: 512
        常见值: 512 (base), 768 (BERT-base), 1024 (BERT-large), 4096 (LLaMA)
        
    num_heads : int
        多头注意力的头数
        默认值: 8
        约束: 必须能整除 d_model
        常见值: 8, 12, 16, 32
        
    num_layers : int
        编码器/解码器的层数
        默认值: 6
        常见值: 6 (base), 12, 24, 32+
        
    d_ff : int
        前馈神经网络的中间层维度
        默认值: 2048 (通常是 d_model 的 4 倍)
        常见值: 2048, 3072, 4096
        
    正则化参数：
    -----------
    dropout : float
        Dropout 概率，用于防止过拟合
        默认值: 0.1
        常见值: 0.0, 0.1, 0.2, 0.3
        
    位置编码参数：
    -------------
    max_len : int
        最大序列长度（用于预计算位置编码）
        默认值: 5000
        建议: 设置为比最长训练序列稍大
        
    use_rope : bool
        是否使用 RoPE (Rotary Positional Embedding)
        默认值: False (使用传统的正弦位置编码)
        设为 True 时会在 MultiHeadAttention 中应用 RoPE
        
    词汇表参数：
    -----------
    src_vocab_size : Optional[int]
        源语言词汇表大小
        默认值: None (需要在具体使用时指定)
        
    tgt_vocab_size : Optional[int]
        目标语言词汇表大小
        默认值: None (需要在具体使用时指定)
        
    其他参数：
    ---------
    pad_idx : int
        Padding token 的索引
        默认值: 0
        
    label_smoothing : float
        标签平滑系数（用于训练时的损失计算）
        默认值: 0.0 (不使用标签平滑)
        常见值: 0.0, 0.1
        
    示例用法：
    ---------
    >>> # Transformer Big 配置
    >>> config_big = TransformerConfig(
    ...     d_model=1024,
    ...     num_heads=16,
    ...     d_ff=4096,
    ...     num_layers=6
    ... )
    
    >>> # BERT-like 配置
    >>> config_bert = TransformerConfig(
    ...     d_model=768,
    ...     num_heads=12,
    ...     d_ff=3072,
    ...     num_layers=12
    ... )
    
    >>> # LLaMA-like 配置
    >>> config_llama = TransformerConfig(
    ...     d_model=4096,
    ...     num_heads=32,
    ...     d_ff=11008,
    ...     num_layers=32,
    ...     use_rope=True
    ... )
    """
    
    # 模型架构参数
    d_model: int = 512
    num_heads: int = 8
    num_layers: int = 6
    d_ff: int = 2048
    
    # 正则化参数
    dropout: float = 0.1
    
    # 位置编码参数
    max_len: int = 5000
    use_rope: bool = False
    
    # 词汇表参数
    src_vocab_size: Optional[int] = None
    tgt_vocab_size: Optional[int] = None
    
    # 其他参数
    pad_idx: int = 0
    label_smoothing: float = 0.0
    
    def __post_init__(self):
        """初始化后的验证"""
        # 验证 d_model 能被 num_heads 整除
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) 必须能被 num_heads ({self.num_heads}) 整除"
            )
        
        # 验证 d_ff 通常是 d_model 的倍数
        if self.d_ff < self.d_model:
            print(f"Warning: d_ff ({self.d_ff}) 小于 d_model ({self.d_model})，这可能不是最优配置")
        
        # 验证 dropout 范围
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout 必须在 [0, 1) 范围内，当前值: {self.dropout}")
    
    @property
    def d_k(self) -> int:
        """每个注意力头的维度"""
        return self.d_model // self.num_heads
    
    



# def get_base_config() -> TransformerConfig:
#     """
#     Transformer Base 配置（来自原论文）
#     d_model=512, num_heads=8, num_layers=6
#     """
#     return TransformerConfig(
#         d_model=512,
#         num_heads=8,
#         num_layers=6,
#         d_ff=2048,
#         dropout=0.1,
#         use_rope=False
#     )


# def get_big_config() -> TransformerConfig:
#     """
#     Transformer Big 配置（来自原论文）
#     d_model=1024, num_heads=16, num_layers=6
#     """
#     return TransformerConfig(
#         d_model=1024,
#         num_heads=16,
#         num_layers=6,
#         d_ff=4096,
#         dropout=0.3,
#         use_rope=False
#     )


# def get_bert_base_config() -> TransformerConfig:
#     """
#     BERT-Base 配置
#     d_model=768, num_heads=12, num_layers=12
#     """
#     return TransformerConfig(
#         d_model=768,
#         num_heads=12,
#         num_layers=12,
#         d_ff=3072,
#         dropout=0.1,
#         use_rope=False
#     )


# def get_llama_7b_config() -> TransformerConfig:
#     """
#     LLaMA-7B 近似配置
#     d_model=4096, num_heads=32, num_layers=32
#     """
#     return TransformerConfig(
#         d_model=4096,
#         num_heads=32,
#         num_layers=32,
#         d_ff=11008,
#         dropout=0.0,
#         use_rope=True,
#         max_len=2048
#     )

