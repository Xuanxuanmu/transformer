import torch
import torch.nn as nn
import math
from typing import Optional
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# 导入已实现的模块（使用 importlib 避免 class 关键字冲突）
import importlib.util
import os

# 动态加载 encoder 模块
encoder_path = os.path.join(project_root, "main", "class", "encoder.py")
spec_encoder = importlib.util.spec_from_file_location("encoder_module", encoder_path)
encoder_module = importlib.util.module_from_spec(spec_encoder)
spec_encoder.loader.exec_module(encoder_module)
Encoder = encoder_module.Encoder

# 动态加载 decoder 模块
decoder_path = os.path.join(project_root, "main", "class", "decoder.py")
spec_decoder = importlib.util.spec_from_file_location("decoder_module", decoder_path)
decoder_module = importlib.util.module_from_spec(spec_decoder)
spec_decoder.loader.exec_module(decoder_module)
Decoder = decoder_module.Decoder

# 动态加载 mask_helper 模块
mask_helper_path = os.path.join(project_root, "main", "class", "mask_helper.py")
spec_mask = importlib.util.spec_from_file_location("mask_helper_module", mask_helper_path)
mask_helper_module = importlib.util.module_from_spec(spec_mask)
spec_mask.loader.exec_module(mask_helper_module)
create_padding_mask = mask_helper_module.create_padding_mask
create_combined_mask = mask_helper_module.create_combined_mask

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
        src_vocab_size: Optional[int] = None
        tgt_vocab_size: Optional[int] = None
        pad_idx: int = 0


class PositionalEncoding(nn.Module):

    
    def __init__(self, d_model: int, max_len: int = 5000):
        """
        初始化位置编码
        
        参数说明：
        ----------
        d_model : int
            模型维度
        max_len : int
            最大序列长度（预计算的范围）
        """
        super(PositionalEncoding, self).__init__()
        
        # ========== 预计算位置编码矩阵 ==========
        # pe: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        
        # position: (max_len, 1)
        # [[0], [1], [2], ..., [max_len-1]]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # div_term: (d_model/2,)
        # 计算 10000^(2i/d_model) 的倒数
        # i = 0, 1, 2, ..., d_model/2-1
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        # 计算正弦和余弦位置编码
        # pe[:, 0::2]: 偶数维度使用 sin
        # pe[:, 1::2]: 奇数维度使用 cos
        pe[:, 0::2] = torch.sin(position * div_term)  # (max_len, d_model/2)
        pe[:, 1::2] = torch.cos(position * div_term)  # (max_len, d_model/2)
        
        # 添加批次维度并转置
        # pe: (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        
        # 注册为 buffer（不参与梯度更新，但会随模型移动到设备）
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        前向传播：将位置编码添加到输入
        
        参数说明：
        ----------
        x : torch.Tensor
            输入张量（通常是词嵌入）
            形状: (batch_size, seq_len, d_model)
        
        返回：
        ------
        output : torch.Tensor
            加上位置编码后的张量
            形状: (batch_size, seq_len, d_model)
        
        计算过程：
        ---------
        步骤 1: 截取位置编码
          self.pe[:, :seq_len, :]
          从预计算的 (1, max_len, d_model) 中截取前 seq_len 个位置
          结果: (1, seq_len, d_model)
        
        步骤 2: 广播相加
          x: (batch_size, seq_len, d_model)
          pe: (1, seq_len, d_model)  # 自动广播到 (batch_size, seq_len, d_model)
          output = x + pe
          结果: (batch_size, seq_len, d_model)
        
        数值示例：
        ---------
        假设 batch_size=2, seq_len=3, d_model=4
        
        输入 x（词嵌入）:
        [[[0.1, 0.2, 0.3, 0.4],    # 批次0, 位置0
          [0.5, 0.6, 0.7, 0.8],    # 批次0, 位置1
          [0.9, 1.0, 1.1, 1.2]],   # 批次0, 位置2
         
         [[0.2, 0.3, 0.4, 0.5],    # 批次1, 位置0
          [0.6, 0.7, 0.8, 0.9],    # 批次1, 位置1
          [1.0, 1.1, 1.2, 1.3]]]   # 批次1, 位置2
        
        位置编码 pe（截取前3个位置）:
        [[[0.0000, 1.0000, 0.0000, 1.0000],    # 位置0
          [0.8415, 0.5403, 0.0464, 0.9989],    # 位置1
          [0.9093, -0.4161, 0.0927, 0.9957]]]  # 位置2
        
        输出 x + pe:
        [[[0.1000, 1.2000, 0.3000, 1.4000],    # 批次0, 位置0
          [1.3415, 1.1403, 0.7464, 1.7989],    # 批次0, 位置1
          [1.8093, 0.5839, 1.1927, 2.1957]],   # 批次0, 位置2
         
         [[0.2000, 1.3000, 0.4000, 1.5000],    # 批次1, 位置0
          [1.4415, 1.2403, 0.8464, 1.8989],    # 批次1, 位置1
          [1.9093, 0.6839, 1.2927, 2.2957]]]   # 批次1, 位置2
        """
        
        # ===== 第1步：截取所需长度的位置编码 =====
        # x: (batch_size, seq_len, d_model)
        # seq_len: int
        seq_len = x.size(1)
        
        # self.pe: (1, max_len, d_model)
        # self.pe[:, :seq_len, :]: (1, seq_len, d_model)
        positional_encoding = self.pe[:, :seq_len, :]
        
        # ===== 第2步：广播相加 =====
        # x: (batch_size, seq_len, d_model)
        # positional_encoding: (1, seq_len, d_model) → 广播到 (batch_size, seq_len, d_model)
        # output: (batch_size, seq_len, d_model)
        output = x + positional_encoding
        
        return output


class Transformer(nn.Module):
    """
    完整的 Transformer 模型
    
    架构说明：
    ---------
    源语言输入 → Src Embedding → + Positional Encoding → Encoder → enc_output
                                                                    ↓
    目标语言输入 → Tgt Embedding → + Positional Encoding → Decoder ←──────┘
                                                          ↓
                                                    Linear → Softmax → 输出概率
    
    组件清单：
    ---------
    1. 源语言词嵌入层 (src_embedding)
    2. 目标语言词嵌入层 (tgt_embedding)
    3. 位置编码层 (positional_encoding)
    4. 编码器 (encoder)
    5. 解码器 (decoder)
    6. 输出投影层 (output_projection)
    
    数学公式：
    ---------
    编码阶段：
    X_src = Embedding(src) × √d_model + PE
    H_enc = Encoder(X_src)
    
    解码阶段：
    X_tgt = Embedding(tgt) × √d_model + PE
    H_dec = Decoder(X_tgt, H_enc)
    
    输出阶段：
    logits = H_dec × W_output^T + b_output
    probs = softmax(logits)
    
    维度变化：
    ---------
    源语言输入: (batch_size, src_len)  # token IDs
    目标语言输入: (batch_size, tgt_len)  # token IDs
    输出: (batch_size, tgt_len, tgt_vocab_size)  # 词汇表概率分布
    """
    
    def __init__(self, config: TransformerConfig):
        """
        初始化完整的 Transformer 模型
        
        参数说明：
        ----------
        config : TransformerConfig
            配置对象，必须包含以下参数：
            - d_model: 模型维度
            - num_heads: 注意力头数
            - num_layers: 编码器/解码器层数
            - d_ff: 前馈网络中间层维度
            - dropout: Dropout 概率
            - src_vocab_size: 源语言词汇表大小（必需）
            - tgt_vocab_size: 目标语言词汇表大小（必需）
            - pad_idx: Padding token 索引
            - max_len: 最大序列长度
            - use_rope: 是否使用 RoPE
            
        异常：
        ------
        ValueError: 如果 vocab_size 未指定
        """
        super(Transformer, self).__init__()
        
        # ========== 验证配置 ==========
        if config.src_vocab_size is None or config.tgt_vocab_size is None:
            raise ValueError(
                "必须指定 src_vocab_size 和 tgt_vocab_size\n"
                "示例: config = TransformerConfig(src_vocab_size=10000, tgt_vocab_size=10000)"
            )
        
        # ========== 保存配置 ==========
        self.config = config
        self.d_model = config.d_model
        self.pad_idx = config.pad_idx
        
        # ========== 1. 词嵌入层 ==========
        # 源语言和目标语言使用独立的嵌入层
        # 嵌入值乘以 √d_model 以平衡与位置编码的量级
        self.src_embedding = nn.Embedding(config.src_vocab_size, config.d_model)
        self.tgt_embedding = nn.Embedding(config.tgt_vocab_size, config.d_model)
        
        # ========== 2. 位置编码层 ==========
        # 如果不使用 RoPE，则使用正弦位置编码
        if not config.use_rope:
            self.positional_encoding = PositionalEncoding(
                d_model=config.d_model,
                max_len=config.max_len
            )
        
        # ========== 3. 编码器 ==========
        self.encoder = Encoder(config)
        
        # ========== 4. 解码器 ==========
        self.decoder = Decoder(config)
        
        # ========== 5. 输出投影层 ==========
        # 将 d_model 维度的向量投影到词汇表大小
        # 输入: (batch_size, tgt_len, d_model)
        # 输出: (batch_size, tgt_len, tgt_vocab_size)
        self.output_projection = nn.Linear(config.d_model, config.tgt_vocab_size)
        
        # ========== 6. 初始化参数 ==========
        # 使用 Xavier 均匀初始化，有助于稳定训练
        self._init_parameters()
    
    def _init_parameters(self):
        """
        初始化模型参数
        
        初始化策略：
        -----------
        1. Embedding 层：Xavier 均匀初始化
        2. Linear 层：Xavier 均匀初始化
        3. Bias: 初始化为 0
        
        为什么使用 Xavier 初始化？
        -------------------------
        - 保持每层的激活值方差一致
        - 防止梯度消失或爆炸
        - 加速收敛
        """
        
        # 初始化所有线性层和嵌入层
        for p in self.parameters():
            if p.dim() > 1:  # 权重矩阵（排除 bias）
                nn.init.xavier_uniform_(p)
        
        # Bias 初始化为 0（PyTorch 默认已经是 0，这里显式声明）
        for name, param in self.named_parameters():
            if 'bias' in name:
                nn.init.constant_(param, 0.0)
    
    def encode(self, src, src_mask=None):
        """
        编码阶段：将源语言序列编码为上下文感知的表示
        
        参数说明：
        ----------
        src : torch.Tensor
            源语言序列（token IDs）
            形状: (batch_size, src_len)
            
            示例：
            src = [[1, 2, 3, 4, 5],    # "I love artificial intelligence"
                   [6, 7, 8, 0, 0]]    # "Hello world <pad> <pad>"
        
        src_mask : torch.Tensor, optional
            源语言的填充掩码
            形状: (batch_size, 1, 1, src_len)
            
            如果为 None，则自动根据 pad_idx 创建
        
        返回：
        ------
        enc_output : torch.Tensor
            编码器的输出
            形状: (batch_size, src_len, d_model)
            
            每个位置的向量都包含了整个句子的上下文信息
        
        计算流程：
        ---------
        步骤 1: 词嵌入
          src: (batch_size, src_len)
          src_embedded = self.src_embedding(src) × √d_model
          src_embedded: (batch_size, src_len, d_model)
          
          为什么乘以 √d_model？
          - 使嵌入值的量级与位置编码相当
          - 原始论文中的技巧
        
        步骤 2: 添加位置编码
          src_embedded: (batch_size, src_len, d_model)
          src_embedded = self.positional_encoding(src_embedded)
          src_embedded: (batch_size, src_len, d_model)
          
        步骤 3: 创建掩码（如果需要）
          如果 src_mask 为 None：
            src_mask = create_padding_mask(src, self.pad_idx)
            src_mask: (batch_size, 1, 1, src_len)
        
        步骤 4: 编码器前向传播
          enc_output = self.encoder(src_embedded, src_mask)
          enc_output: (batch_size, src_len, d_model)
        """
        
        # ===== 第1步：词嵌入 =====
        # src: (batch_size, src_len)
        # src_embedding.weight: (src_vocab_size, d_model)
        # src_embedded: (batch_size, src_len, d_model)
        src_embedded = self.src_embedding(src)
        
        # 乘以 √d_model 以平衡量级
        src_embedded = src_embedded * math.sqrt(self.d_model)
        
        # ===== 第2步：添加位置编码 =====
        # 如果不使用 RoPE，则添加正弦位置编码
        if not self.config.use_rope:
            # src_embedded: (batch_size, src_len, d_model)
            # 输出: (batch_size, src_len, d_model)
            src_embedded = self.positional_encoding(src_embedded)
        
        # ===== 第3步：创建掩码=====
        if src_mask is None:
            # src: (batch_size, src_len)
            # src_mask: (batch_size, 1, 1, src_len)
            src_mask = create_padding_mask(src, self.pad_idx)
        
        # ===== 第4步：编码器前向传播 =====
        # src_embedded: (batch_size, src_len, d_model)
        # src_mask: (batch_size, 1, 1, src_len)
        # enc_output: (batch_size, src_len, d_model)
        enc_output = self.encoder(src_embedded, src_mask)
        
        return enc_output
    
    def decode(self, tgt, enc_output, src_mask=None, tgt_mask=None):
        """
        解码阶段：基于编码器输出和目标语言历史生成预测
        
        参数说明：
        ----------
        tgt : torch.Tensor
            目标语言序列（token IDs）
            形状: (batch_size, tgt_len)
            
            注意：在训练时，这是完整的 target 序列（teacher forcing）
            在推理时，这是已生成的部分序列
        
        enc_output : torch.Tensor
            编码器的输出
            形状: (batch_size, src_len, d_model)
        
        src_mask : torch.Tensor, optional
            源语言的填充掩码
            形状: (batch_size, 1, 1, src_len)
            
            如果为 None，则不使用掩码
        
        tgt_mask : torch.Tensor, optional
            目标语言的组合掩码（填充掩码 + 前瞻掩码）
            形状: (batch_size, 1, tgt_len, tgt_len)
            
            如果为 None，则自动根据 tgt 创建
        
        返回：
        ------
        dec_output : torch.Tensor
            解码器的输出
            形状: (batch_size, tgt_len, d_model)
        
        计算流程：
        ---------
        步骤 1: 词嵌入
          tgt: (batch_size, tgt_len)
          tgt_embedded = self.tgt_embedding(tgt) × √d_model
          tgt_embedded: (batch_size, tgt_len, d_model)
        
        步骤 2: 添加位置编码
          tgt_embedded: (batch_size, tgt_len, d_model)
          tgt_embedded = self.positional_encoding(tgt_embedded)
          tgt_embedded: (batch_size, tgt_len, d_model)
        
        步骤 3: 创建掩码（如果需要）
          如果 tgt_mask 为 None：
            tgt_mask = create_combined_mask(tgt, self.pad_idx)
            tgt_mask: (batch_size, 1, tgt_len, tgt_len)
        
        步骤 4: 解码器前向传播
          dec_output = self.decoder(tgt_embedded, enc_output, src_mask, tgt_mask)
          dec_output: (batch_size, tgt_len, d_model)
        """
        
        # ===== 第1步：词嵌入 =====
        # tgt: (batch_size, tgt_len)
        # tgt_embedding.weight: (tgt_vocab_size, d_model)
        # tgt_embedded: (batch_size, tgt_len, d_model)
        tgt_embedded = self.tgt_embedding(tgt)
        
        # 乘以 √d_model
        tgt_embedded = tgt_embedded * math.sqrt(self.d_model)
        
        # ===== 第2步：添加位置编码 =====
        if not self.config.use_rope:
            # tgt_embedded: (batch_size, tgt_len, d_model)
            # 输出: (batch_size, tgt_len, d_model)
            tgt_embedded = self.positional_encoding(tgt_embedded)
        
        # ===== 第3步：创建掩码（如果需要）=====
        if tgt_mask is None:
            # tgt: (batch_size, tgt_len)
            # tgt_mask: (batch_size, 1, tgt_len, tgt_len)
            tgt_mask = create_combined_mask(tgt, self.pad_idx)
        
        # ===== 第4步：解码器前向传播 =====
        # tgt_embedded: (batch_size, tgt_len, d_model)
        # enc_output: (batch_size, src_len, d_model)
        # src_mask: (batch_size, 1, 1, src_len)
        # tgt_mask: (batch_size, 1, tgt_len, tgt_len)
        # dec_output: (batch_size, tgt_len, d_model)
        dec_output = self.decoder(tgt_embedded, enc_output, src_mask, tgt_mask)
        
        return dec_output
    
    def forward(self, src, tgt):
        """
        Transformer 的完整前向传播
        
        参数说明：
        ----------
        src : torch.Tensor
            源语言序列（token IDs）
            形状: (batch_size, src_len)
        
        tgt : torch.Tensor
            目标语言序列（token IDs）
            形状: (batch_size, tgt_len)
        
        返回：
        ------
        output : torch.Tensor
            输出 logits（未归一化的概率）
            形状: (batch_size, tgt_len, tgt_vocab_size)
            
            可以通过 softmax 转换为概率分布：
            probs = softmax(output, dim=-1)
        
        计算流程：
        ---------
        步骤 1: 编码
          enc_output = self.encode(src)
          enc_output: (batch_size, src_len, d_model)
        
        步骤 2: 解码
          dec_output = self.decode(tgt, enc_output)
          dec_output: (batch_size, tgt_len, d_model)
        
        步骤 3: 输出投影
          logits = self.output_projection(dec_output)
          logits: (batch_size, tgt_len, tgt_vocab_size)
        
        数值示例：
        ---------
        假设 batch_size=2, src_len=8, tgt_len=6, tgt_vocab_size=10000
        
        输入:
          src: (2, 8)   # [[1,2,3,4,5,0,0,0], [1,2,3,4,5,6,7,0]]
          tgt: (2, 6)   # [[1,2,3,4,0,0], [1,2,3,4,5,0]]
        
        步骤 1: 编码
          enc_output: (2, 8, 512)
        
        步骤 2: 解码
          dec_output: (2, 6, 512)
        
        步骤 3: 输出投影
          output: (2, 6, 10000)
          
          output[0, 0, :] 是批次0位置0的词汇表 logits
          output[0, 0, :].argmax() 是预测的词 ID
        
        训练时的损失计算：
        ----------------
        # target: (batch_size, tgt_len)  # 真实的词 IDs
        # output: (batch_size, tgt_len, tgt_vocab_size)
        
        # 调整形状以适配 CrossEntropyLoss
        output_flat = output.view(-1, tgt_vocab_size)  # (B*L, V)
        target_flat = target.view(-1)                   # (B*L)
        
        # 计算交叉熵损失
        loss = criterion(output_flat, target_flat)
        """
        
        # ===== 第1步：编码源语言序列 =====
        # src: (batch_size, src_len)
        # enc_output: (batch_size, src_len, d_model)
        enc_output = self.encode(src)
        
        # ===== 第2步：解码目标语言序列 =====
        # tgt: (batch_size, tgt_len)
        # enc_output: (batch_size, src_len, d_model)
        # dec_output: (batch_size, tgt_len, d_model)
        dec_output = self.decode(tgt, enc_output)
        
        # ===== 第3步：输出投影到词汇表 =====
        # dec_output: (batch_size, tgt_len, d_model)
        # output_projection.weight: (tgt_vocab_size, d_model)
        # output: (batch_size, tgt_len, tgt_vocab_size)
        output = self.output_projection(dec_output)
        
        return output
    
    def generate(self, src, max_len=50, start_token=1, end_token=2):
        """
        自回归生成（推理模式）
        
        作用：
        -----
        在推理时，逐个 token 生成目标序列
        
        参数说明：
        ----------
        src : torch.Tensor
            源语言序列
            形状: (batch_size, src_len)
        
        max_len : int
            最大生成长度
        
        start_token : int
            起始 token 的 ID（通常是 <sos> 或 <bos>）
        
        end_token : int
            结束 token 的 ID（通常是 <eos>）
        
        返回：
        ------
        generated : torch.Tensor
            生成的目标序列
            形状: (batch_size, generated_len)
        
        生成流程：
        ---------
        步骤 1: 编码源语言（只执行一次）
          enc_output = self.encode(src)
        
        步骤 2: 初始化解码器输入
          decoded = [start_token]
        
        步骤 3: 逐 token 生成
          for t in range(max_len):
            # 将已生成的序列输入解码器
            tgt = tensor(decoded)
            dec_output = self.decode(tgt, enc_output)
            
            # 获取最后一个位置的预测
            logits = self.output_projection(dec_output[:, -1:, :])
            next_token = argmax(logits)
            
            # 添加到序列
            decoded.append(next_token)
            
            # 如果生成结束 token，提前停止
            if next_token == end_token:
              break
        
        步骤 4: 返回生成的序列
        
        注意：
        -----
        这是一个简化的贪婪搜索实现
        实际应用中可以使用 Beam Search 等更高级的策略
        """
        
        self.eval()  # 切换到评估模式
        
        with torch.no_grad():
            # ===== 第1步：编码源语言 =====
            enc_output = self.encode(src)
            batch_size = src.size(0)
            
            # 创建源语言掩码
            src_mask = create_padding_mask(src, self.pad_idx)
            
            # ===== 第2步：初始化解码器输入 =====
            # 以 start_token 开始
            decoded = [[start_token] for _ in range(batch_size)]
            finished = [False] * batch_size  # 标记每个样本是否完成
            
            # ===== 第3步：逐 token 生成 =====
            for step in range(max_len):
                # 将已生成的序列转换为 tensor
                # tgt: (batch_size, current_len)
                tgt = torch.tensor(decoded, dtype=torch.long, device=src.device)
                
                # 创建目标语言掩码（组合掩码：填充 + 前瞻）
                tgt_mask = create_combined_mask(tgt, self.pad_idx)
                
                # 解码
                # dec_output: (batch_size, current_len, d_model)
                dec_output = self.decode(tgt, enc_output, src_mask, tgt_mask)
                
                # 获取最后一个位置的 logits
                # dec_output[:, -1:, :]: (batch_size, 1, d_model)
                # logits: (batch_size, 1, tgt_vocab_size)
                logits = self.output_projection(dec_output[:, -1:, :])
                
                # 应用 softmax 获取概率（可选，用于调试）
                # probs = torch.softmax(logits, dim=-1)
                
                # 贪婪选择：取概率最大的 token
                # next_tokens: (batch_size, 1)
                next_tokens = logits.argmax(dim=-1)
                
                # 添加到序列
                for i in range(batch_size):
                    if not finished[i]:
                        token_id = next_tokens[i, 0].item()
                        decoded[i].append(token_id)
                        
                        # 检查是否生成结束 token
                        if token_id == end_token:
                            finished[i] = True
                
                # 如果所有样本都完成，提前停止
                if all(finished):
                    break
            
            # ===== 第4步：返回生成的序列 =====
            # 找到最长序列的长度
            max_generated_len = max(len(seq) for seq in decoded)
            
            # 填充到相同长度
            generated = []
            for seq in decoded:
                padding_len = max_generated_len - len(seq)
                padded_seq = seq + [self.pad_idx] * padding_len
                generated.append(padded_seq)
            
            # 转换为 tensor
            # generated: (batch_size, max_generated_len)
            generated = torch.tensor(generated, dtype=torch.long, device=src.device)
        
        self.train()  # 切换回训练模式
        
        return generated
