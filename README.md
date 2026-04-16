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
