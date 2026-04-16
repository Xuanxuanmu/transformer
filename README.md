# Transformer 完整实现项目

## 📋 项目概述

这是一个从零实现的完整 Transformer 模型，基于论文 "Attention Is All You Need"。所有组件都使用 PyTorch 实现，包含详细的中文注释和维度说明。

---

## 📁 项目结构

```
transformer learning/
├── README.md                    # 项目文档
├── requirements.txt             # 依赖管理
│
├── config/                      # 配置模块
│   ├── __init__.py
│   └── transformer_config.py    # Transformer 全局配置
│
├── transformer/                 # 核心包
│   ├── __init__.py              # 导出主要类
│   │
│   ├── attention/               # 注意力机制子模块
│   │   ├── __init__.py
│   │   ├── multi_head.py        # 多头注意力
│   │   └── rope.py              # RoPE 位置编码
│   │
│   ├── layers/                  # 网络层子模块
│   │   ├── __init__.py
│   │   ├── feed_forward.py      # 前馈网络
│   │   ├── add_norm.py          # 残差+归一化
│   │   └── positional_encoding.py # 正弦位置编码
│   │
│   ├── encoder/                 # 编码器子模块
│   │   ├── __init__.py
│   │   ├── encoder_layer.py     # 编码器单层
│   │   └── encoder.py           # 完整编码器
│   │
│   ├── decoder/                 # 解码器子模块
│   │   ├── __init__.py
│   │   ├── decoder_layer.py     # 解码器单层
│   │   └── decoder.py           # 完整解码器
│   │
│   ├── utils/                   # 工具函数
│   │   ├── __init__.py
│   │   └── mask_helper.py       # 掩码创建工具
│   │
│   └── model.py                 # 完整 Transformer 模型
│
├── tests/                       # 测试目录
│   ├── __init__.py
│   └── test_transformer.py      # 组件测试
│
└── examples/                    # 使用示例
    ├── __init__.py
    └── basic_usage.py           # 基本使用示例

