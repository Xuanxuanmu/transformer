# Transformer 完整实现项目

## 📋 项目概述

这是一个从零实现的完整 Transformer 模型，基于论文 "Attention Is All You Need"。所有组件都使用 PyTorch 实现，包含详细的中文注释和维度说明。

---

## 📁 项目结构

```
transformer learning/
├── config.py                    # 全局配置管理
├── mask_helper.py               # 掩码工具函数
├── MultiHeadAttention.py        # 多头注意力机制
├── FeedForward.py               # 前馈神经网络
├── addnorm.py                   # 残差连接 + 层归一化
├── positionalencoding.py        # 位置编码（备用）
├── RoPEPositionalEncoding.py    # RoPE 位置编码
├── encoder.py                   # 编码器（EncoderLayer + Encoder）
├── decoder.py                   # 解码器（DecoderLayer + Decoder）
├── transformer.py               # 完整 Transformer 模型
├── test_transformer.py          # 组件测试脚本
├── test_full_transformer.py     # 完整模型测试脚本
└── README.md                    # 本文档
```

---

## 🎯 已实现的组件

### 1. **核心组件**

#### ✅ [MultiHeadAttention](file://d:\transformer%20learning\MultiHeadAttention.py) - 多头注意力机制
- 缩放点积注意力（Scaled Dot-Product Attention）
- 多头拆分与合并
- 支持 RoPE 位置编码（可选）
- 支持掩码（Padding Mask / Look-ahead Mask）

**关键特性：**
- 输入形状：`(batch_size, seq_len, d_model)`
- 输出形状：`(batch_size, seq_len, d_model)`
- 注意力权重：`(batch_size, num_heads, seq_len_q, seq_len_k)`

---

#### ✅ [FeedForward](file://d:\transformer%20learning\FeedForward.py) - 前馈神经网络
- Position-wise 全连接网络
- 扩展-压缩结构（d_model → d_ff → d_model）
- ReLU 激活函数
- Dropout 正则化

**关键特性：**
- 对每个位置独立应用相同的变换
- 增强模型的非线性表达能力

---

#### ✅ [AddNorm](file://d:\transformer%20learning\addnorm.py) - 残差连接 + 层归一化
- 残差连接（Residual Connection）
- Layer Normalization
- Dropout 正则化

**数学公式：**
```
output = LayerNorm(x + Dropout(sublayer(x)))
```

---

### 2. **位置编码**

#### ✅ [PositionalEncoding](file://d:\transformer%20learning\transformer.py#L27-L135) - 正弦位置编码
- 预计算正弦/余弦位置编码
- 支持任意序列长度
- 使用 `register_buffer` 注册

**数学公式：**
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

#### ✅ [RoPEPositionalEncoding](file://d:\transformer%20learning\RoPEPositionalEncoding.py) - RoPE 位置编码
- 旋转位置编码（Rotary Positional Embedding）
- 更好的相对位置建模
- 可在 MultiHeadAttention 中启用

---

### 3. **编码器**

#### ✅ [EncoderLayer](file://d:\transformer%20learning\encoder.py#L26-L196) - 编码器单层
- Multi-Head Self-Attention
- Add & Norm
- FeedForward
- Add & Norm

**架构：**
```
输入 → [Self-Attention] → AddNorm → [FeedForward] → AddNorm → 输出
```

---

#### ✅ [Encoder](file://d:\transformer%20learning\encoder.py#L199-L353) - 完整编码器
- 堆叠 N 个 EncoderLayer
- 输入 Dropout
- 使用 `nn.ModuleList` 管理子模块

**维度变化：**
- 输入：`(batch_size, src_len, d_model)`
- 输出：`(batch_size, src_len, d_model)`

---

### 4. **解码器**

#### ✅ [DecoderLayer](file://d:\transformer%20learning\decoder.py#L28-L257) - 解码器单层
- Masked Multi-Head Self-Attention（防止看到未来）
- Add & Norm
- Multi-Head Cross-Attention（关注编码器输出）
- Add & Norm
- FeedForward
- Add & Norm

**架构：**
```
输入 → [Masked Self-Attention] → AddNorm 
     → [Cross-Attention] → AddNorm 
     → [FeedForward] → AddNorm → 输出
```

---

#### ✅ [Decoder](file://d:\transformer%20learning\decoder.py#L260-L399) - 完整解码器
- 堆叠 N 个 DecoderLayer
- 输入 Dropout
- 支持源语言和目标语言掩码

**维度变化：**
- 输入：`(batch_size, tgt_len, d_model)`
- 输出：`(batch_size, tgt_len, d_model)`

---

### 5. **掩码工具**

#### ✅ [mask_helper.py](file://d:\transformer%20learning\mask_helper.py) - 掩码工具函数

**提供的函数：**

1. **`create_padding_mask(seq, pad_idx)`**
   - 创建填充掩码
   - 遮蔽 padding 位置
   - 形状：`(batch_size, 1, 1, seq_len)`

2. **`create_lookahead_mask(size)`**
   - 创建前瞻掩码（因果掩码）
   - 防止看到未来位置
   - 形状：`(1, 1, size, size)`

3. **`create_combined_mask(tgt_seq, pad_idx)`**
   - 组合填充掩码和前瞻掩码
   - 用于解码器的 Masked Self-Attention
   - 形状：`(batch_size, 1, tgt_len, tgt_len)`

---

### 6. **完整模型**

#### ✅ [Transformer](file://d:\transformer%20learning\transformer.py#L138-L565) - 完整 Transformer 模型

**组件清单：**
1. Src Embedding（源语言词嵌入）
2. Tgt Embedding（目标语言词嵌入）
3. Positional Encoding（位置编码）
4. Encoder（编码器）
5. Decoder（解码器）
6. Output Projection（输出投影）

**主要方法：**

1. **`encode(src, src_mask)`**
   - 编码源语言序列
   - 返回上下文感知的表示

2. **`decode(tgt, enc_output, src_mask, tgt_mask)`**
   - 解码目标语言序列
   - 基于编码器输出生成预测

3. **`forward(src, tgt)`**
   - 完整的前向传播
   - 返回 logits：`(batch_size, tgt_len, tgt_vocab_size)`

4. **`generate(src, max_len, start_token, end_token)`**
   - 自回归生成（推理模式）
   - 逐个 token 生成目标序列

---

## 🔧 配置管理

### [TransformerConfig](file://d:\transformer%20learning\config.py#L24-L150) - 全局配置类

**使用方式：**

```python
from config import TransformerConfig

# 使用默认配置
config = TransformerConfig()

# 自定义配置
config = TransformerConfig(
    d_model=512,
    num_heads=8,
    num_layers=6,
    d_ff=2048,
    dropout=0.1,
    src_vocab_size=10000,
    tgt_vocab_size=10000,
    pad_idx=0,
    max_len=5000,
    use_rope=False
)
```

**配置参数说明：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `d_model` | int | 512 | 模型维度 |
| `num_heads` | int | 8 | 注意力头数 |
| `num_layers` | int | 6 | 编码器/解码器层数 |
| `d_ff` | int | 2048 | 前馈网络中间层维度 |
| `dropout` | float | 0.1 | Dropout 概率 |
| `src_vocab_size` | Optional[int] | None | 源语言词汇表大小 |
| `tgt_vocab_size` | Optional[int] | None | 目标语言词汇表大小 |
| `pad_idx` | int | 0 | Padding token 索引 |
| `max_len` | int | 5000 | 最大序列长度 |
| `use_rope` | bool | False | 是否使用 RoPE |

---

## 🚀 快速开始

### 1. 创建模型

```python
from config import TransformerConfig
from transformer import Transformer

# 创建配置
config = TransformerConfig(
    d_model=512,
    num_heads=8,
    num_layers=6,
    d_ff=2048,
    dropout=0.1,
    src_vocab_size=10000,
    tgt_vocab_size=10000,
    pad_idx=0
)

# 创建模型
model = Transformer(config)
```

---

### 2. 训练模式

```python
import torch
import torch.nn as nn

# 准备数据
src = torch.randint(1, 10000, (32, 20))  # (batch_size, src_len)
tgt = torch.randint(1, 10000, (32, 18))  # (batch_size, tgt_len)
target = torch.randint(1, 10000, (32, 18))  # 真实标签

# 前向传播
output = model(src, tgt)  # (32, 18, 10000)

# 计算损失
criterion = nn.CrossEntropyLoss(ignore_index=0)
output_flat = output.view(-1, config.tgt_vocab_size)
target_flat = target.view(-1)
loss = criterion(output_flat, target_flat)

# 反向传播
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

---

### 3. 推理模式

```python
model.eval()

# 源语言输入
src = torch.tensor([[1, 2, 3, 4, 5]])  # (1, src_len)

# 自回归生成
generated = model.generate(
    src,
    max_len=50,
    start_token=1,  # <sos>
    end_token=2     # <eos>
)

print(f"生成的序列: {generated.tolist()}")
```

---

## 📊 维度变化详解

### 完整的前向传播流程

假设：
- `batch_size = 32`
- `src_len = 20`
- `tgt_len = 18`
- `d_model = 512`
- `src_vocab_size = 10000`
- `tgt_vocab_size = 10000`

```
步骤 1: 源语言嵌入
  src: (32, 20)
  ↓ src_embedding
  src_embedded: (32, 20, 512)
  ↓ × √d_model
  src_embedded: (32, 20, 512)
  ↓ positional_encoding
  src_embedded: (32, 20, 512)

步骤 2: 编码器
  src_embedded: (32, 20, 512)
  ↓ Encoder (6 layers)
  enc_output: (32, 20, 512)

步骤 3: 目标语言嵌入
  tgt: (32, 18)
  ↓ tgt_embedding
  tgt_embedded: (32, 18, 512)
  ↓ × √d_model
  tgt_embedded: (32, 18, 512)
  ↓ positional_encoding
  tgt_embedded: (32, 18, 512)

步骤 4: 解码器
  tgt_embedded: (32, 18, 512)
  enc_output: (32, 20, 512)
  ↓ Decoder (6 layers)
  dec_output: (32, 18, 512)

步骤 5: 输出投影
  dec_output: (32, 18, 512)
  ↓ output_projection
  output: (32, 18, 10000)

最终输出：
  output[i, j, k] 表示批次 i、位置 j、词 k 的 logits
```

---

## 🧪 测试

### 运行组件测试

```bash
python test_transformer.py
```

**测试内容：**
- ✅ 掩码函数
- ✅ 基础组件（Attention, FeedForward, AddNorm）
- ✅ Encoder
- ✅ Decoder
- ✅ 端到端测试

---

### 运行完整模型测试

```bash
python test_full_transformer.py
```

**测试内容：**
- ✅ 前向传播
- ✅ 训练流程
- ✅ 生成（推理）
- ✅ 组件集成
- ✅ 不同配置

---

## 📝 设计原则

### 1. **职责分离**
- 每个模块只负责单一功能
- 底层函数不关心上层逻辑
- 便于复用和测试

### 2. **配置集中管理**
- 所有超参数在 [config.py](file://d:\transformer%20learning\config.py) 中定义
- 避免重复定义
- 易于实验不同配置

### 3. **详细的注释**
- 每个参数都有说明
- 每个维度变化都有解释
- 提供数值示例

### 4. **遵循 PyTorch 规范**
- 使用 `nn.Module` 类
- 使用 `nn.ModuleList` 管理子模块
- 使用 `register_buffer` 注册非训练参数
- forward 只负责前向计算

---

## 🎓 学习资源

### 原始论文
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

### 相关博客
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [Transformers from Scratch](https://e2eml.school/transformers.html)

### 代码参考
- [PyTorch Official Implementation](https://pytorch.org/tutorials/beginner/transformer_tutorial.html)
- [Harvard NLP Annotated Transformer](http://nlp.seas.harvard.edu/2018/04/03/attention.html)

---

## 🛠️ 常见问题

### Q1: 为什么需要位置编码？
**A:** Transformer 没有递归或卷积结构，无法天然感知 token 的顺序。位置编码为每个位置注入位置信息。

### Q2: 为什么要乘以 √d_model？
**A:** 使嵌入值的量级与位置编码相当，避免某一方主导另一方。这是原始论文中的技巧。

### Q3: Masked Self-Attention 的作用是什么？
**A:** 在解码器中防止当前位置看到未来位置的信息，确保自回归生成时的因果性。

### Q4: Cross-Attention 中 Q、K、V 分别来自哪里？
**A:** 
- Q 来自解码器（当前生成的目标序列）
- K 和 V 来自编码器（源语言的上下文表示）
- 这让解码器能够关注源语言的相关信息

### Q5: 为什么使用 LayerNorm 而不是 BatchNorm？
**A:** 
- LayerNorm 对每个样本的每个位置独立归一化
- 适合变长序列
- 不受批次大小影响
- 在 NLP 任务中表现更好

---

## 📈 性能优化建议

### 1. 使用混合精度训练
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

with autocast():
    output = model(src, tgt)
    loss = criterion(output.view(-1, vocab_size), target.view(-1))

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### 2. 梯度裁剪
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### 3. 学习率调度
```python
from transformers import get_linear_schedule_with_warmup

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=4000,
    num_training_steps=total_steps
)
```

### 4. 使用 Beam Search
```python
# 替换贪婪搜索为 Beam Search
# 可以提高生成质量
```

---

## 🎉 总结

你现在拥有一个**完整的、可运行的 Transformer 实现**！

**包括的组件：**
- ✅ MultiHeadAttention（多头注意力）
- ✅ FeedForward（前馈神经网络）
- ✅ AddNorm（残差连接 + 层归一化）
- ✅ PositionalEncoding（位置编码）
- ✅ Encoder（编码器）
- ✅ Decoder（解码器）
- ✅ Mask Helper（掩码工具）
- ✅ Transformer（完整模型）

**可以进行的应用：**
- 🌐 机器翻译
- 📝 文本生成
- 💬 对话系统
- 📄 文本摘要
- 🔍 问答系统

**祝你学习愉快！🎊**
