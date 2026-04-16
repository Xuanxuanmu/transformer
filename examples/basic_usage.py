"""
Transformer 基本使用示例

展示如何配置、创建和使用 Transformer 模型
"""

import torch
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.transformer_config import TransformerConfig
from transformer.model import Transformer


def example_basic_usage():
    """基本使用示例"""
    print("=" * 70)
    print("示例 1: 基本使用")
    print("=" * 70)
    
    # 1. 创建配置
    config = TransformerConfig(
        d_model=512,           # 模型维度
        num_heads=8,           # 注意力头数
        num_layers=6,          # 编码器/解码器层数
        d_ff=2048,             # 前馈网络中间层维度
        dropout=0.1,           # Dropout 概率
        src_vocab_size=10000,  # 源语言词汇表大小
        tgt_vocab_size=10000   # 目标语言词汇表大小
    )
    
    # 2. 创建模型
    model = Transformer(config)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 3. 准备输入数据
    batch_size = 2
    src_len = 10
    tgt_len = 8
    
    src = torch.randint(0, config.src_vocab_size, (batch_size, src_len))
    tgt = torch.randint(0, config.tgt_vocab_size, (batch_size, tgt_len))
    
    print(f"\n源序列形状: {src.shape}")
    print(f"目标序列形状: {tgt.shape}")
    
    # 4. 前向传播
    output = model(src, tgt)
    print(f"输出形状: {output.shape}")
    print(f"输出含义: (batch_size={batch_size}, tgt_len={tgt_len}, vocab_size={config.tgt_vocab_size})")
    
    # 5. 获取预测结果
    predictions = output.argmax(dim=-1)
    print(f"预测结果形状: {predictions.shape}")
    print(f"预测的 token IDs: {predictions[0].tolist()}")
    
    print("\n✓ 基本使用示例完成\n")


def example_different_configs():
    """不同配置示例"""
    print("=" * 70)
    print("示例 2: 不同配置对比")
    print("=" * 70)
    
    configs = {
        "Transformer Base": TransformerConfig(
            d_model=512, num_heads=8, num_layers=6, d_ff=2048,
            src_vocab_size=1000, tgt_vocab_size=1000
        ),
        "Transformer Big": TransformerConfig(
            d_model=1024, num_heads=16, num_layers=6, d_ff=4096,
            src_vocab_size=1000, tgt_vocab_size=1000
        ),
        "Small Test Model": TransformerConfig(
            d_model=256, num_heads=4, num_layers=2, d_ff=1024,
            src_vocab_size=1000, tgt_vocab_size=1000
        )
    }
    
    for name, config in configs.items():
        model = Transformer(config)
        num_params = sum(p.numel() for p in model.parameters())
        print(f"{name:25s}: {num_params:>10,} 参数")
    
    print("\n✓ 配置对比示例完成\n")


def example_encode_decode():
    """编码-解码分离示例"""
    print("=" * 70)
    print("示例 3: 编码和解码分离")
    print("=" * 70)
    
    config = TransformerConfig(
        d_model=512, num_heads=8, num_layers=2,
        src_vocab_size=1000, tgt_vocab_size=1000
    )
    
    model = Transformer(config)
    
    # 准备输入
    batch_size = 1
    src = torch.randint(0, config.src_vocab_size, (batch_size, 10))
    tgt = torch.randint(0, config.tgt_vocab_size, (batch_size, 8))
    
    # 1. 编码阶段
    print("编码阶段:")
    enc_output = model.encode(src)
    print(f"  输入形状: {src.shape}")
    print(f"  编码输出形状: {enc_output.shape}")
    print(f"  每个位置的向量都包含了整个句子的上下文信息")
    
    # 2. 解码阶段
    print("\n解码阶段:")
    dec_output = model.decode(tgt, enc_output)
    print(f"  目标输入形状: {tgt.shape}")
    print(f"  解码输出形状: {dec_output.shape}")
    
    # 3. 输出投影
    print("\n输出投影:")
    logits = model.output_projection(dec_output)
    print(f"  Logits 形状: {logits.shape}")
    print(f"  可以通过 softmax 转换为概率分布")
    
    print("\n✓ 编码-解码分离示例完成\n")


def example_generation():
    """自回归生成示例"""
    print("=" * 70)
    print("示例 4: 自回归生成（推理模式）")
    print("=" * 70)
    
    config = TransformerConfig(
        d_model=512, num_heads=8, num_layers=2,
        src_vocab_size=1000, tgt_vocab_size=1000
    )
    
    model = Transformer(config)
    model.eval()  # 切换到评估模式
    
    # 准备源序列
    batch_size = 1
    src = torch.randint(0, config.src_vocab_size, (batch_size, 10))
    
    print(f"源序列: {src[0].tolist()}")
    
    # 生成目标序列
    with torch.no_grad():
        generated = model.generate(
            src,
            max_len=20,      # 最大生成长度
            start_token=1,   # <sos> token
            end_token=2      # <eos> token
        )
    
    print(f"生成序列: {generated[0].tolist()}")
    print(f"生成长度: {generated.shape[1]}")
    
    print("\n✓ 自回归生成示例完成\n")


def example_with_rope():
    """使用 RoPE 位置编码示例"""
    print("=" * 70)
    print("示例 5: 使用 RoPE 位置编码")
    print("=" * 70)
    
    config = TransformerConfig(
        d_model=512,
        num_heads=8,
        num_layers=2,
        use_rope=True,       # 启用 RoPE
        src_vocab_size=1000,
        tgt_vocab_size=1000
    )
    
    model = Transformer(config)
    
    batch_size = 1
    src = torch.randint(0, config.src_vocab_size, (batch_size, 10))
    tgt = torch.randint(0, config.tgt_vocab_size, (batch_size, 8))
    
    output = model(src, tgt)
    
    print(f"使用 RoPE 位置编码")
    print(f"输出形状: {output.shape}")
    print(f"RoPE 的优势: 更好的外推性，可以处理比训练时更长的序列")
    
    print("\n✓ RoPE 示例完成\n")


if __name__ == "__main__":
    print("\n开始运行 Transformer 使用示例...\n")
    
    try:
        example_basic_usage()
        example_different_configs()
        example_encode_decode()
        example_generation()
        example_with_rope()
        
        print("\n" + "=" * 70)
        print("所有示例运行完成！✓")
        print("=" * 70)
        print("\n提示: 查看代码了解更多细节和参数说明")
    except Exception as e:
        print(f"\n✗ 示例运行失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
