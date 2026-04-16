"""
Transformer 模型测试脚本

测试各个组件和完整模型的功能
"""

import torch
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.transformer_config import TransformerConfig
from transformer.model import Transformer
from transformer.attention.multi_head import MultiHeadAttention
from transformer.layers.feed_forward import FeedForward
from transformer.encoder.encoder import Encoder
from transformer.decoder.decoder import Decoder


def test_multihead_attention():
    """测试多头注意力机制"""
    print("=" * 60)
    print("测试: Multi-Head Attention")
    print("=" * 60)
    
    config = TransformerConfig(d_model=512, num_heads=8)
    attention = MultiHeadAttention(config)
    
    batch_size = 2
    seq_len = 10
    
    query = torch.randn(batch_size, seq_len, config.d_model)
    key = torch.randn(batch_size, seq_len, config.d_model)
    value = torch.randn(batch_size, seq_len, config.d_model)
    
    output, weights = attention(query, key, value)
    
    print(f"输入形状: {query.shape}")
    print(f"输出形状: {output.shape}")
    print(f"注意力权重形状: {weights.shape}")
    assert output.shape == (batch_size, seq_len, config.d_model)
    print("✓ Multi-Head Attention 测试通过\n")


def test_feed_forward():
    """测试前馈神经网络"""
    print("=" * 60)
    print("测试: Feed Forward Network")
    print("=" * 60)
    
    config = TransformerConfig(d_model=512, d_ff=2048)
    ff = FeedForward(config)
    
    batch_size = 2
    seq_len = 10
    x = torch.randn(batch_size, seq_len, config.d_model)
    
    output = ff(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    assert output.shape == (batch_size, seq_len, config.d_model)
    print("✓ Feed Forward Network 测试通过\n")


def test_encoder():
    """测试编码器"""
    print("=" * 60)
    print("测试: Encoder")
    print("=" * 60)
    
    config = TransformerConfig(d_model=512, num_heads=8, num_layers=2)
    encoder = Encoder(config)
    
    batch_size = 2
    seq_len = 10
    x = torch.randn(batch_size, seq_len, config.d_model)
    
    output = encoder(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    assert output.shape == (batch_size, seq_len, config.d_model)
    print("✓ Encoder 测试通过\n")


def test_decoder():
    """测试解码器"""
    print("=" * 60)
    print("测试: Decoder")
    print("=" * 60)
    
    config = TransformerConfig(d_model=512, num_heads=8, num_layers=2)
    decoder = Decoder(config)
    
    batch_size = 2
    tgt_len = 8
    src_len = 10
    
    tgt = torch.randn(batch_size, tgt_len, config.d_model)
    enc_output = torch.randn(batch_size, src_len, config.d_model)
    
    output = decoder(tgt, enc_output)
    
    print(f"目标输入形状: {tgt.shape}")
    print(f"编码器输出形状: {enc_output.shape}")
    print(f"解码器输出形状: {output.shape}")
    assert output.shape == (batch_size, tgt_len, config.d_model)
    print("✓ Decoder 测试通过\n")


def test_full_transformer():
    """测试完整Transformer模型"""
    print("=" * 60)
    print("测试: Full Transformer Model")
    print("=" * 60)
    
    config = TransformerConfig(
        d_model=512,
        num_heads=8,
        num_layers=2,
        d_ff=2048,
        src_vocab_size=1000,
        tgt_vocab_size=1000
    )
    
    model = Transformer(config)
    
    batch_size = 2
    src_len = 10
    tgt_len = 8
    
    src = torch.randint(0, config.src_vocab_size, (batch_size, src_len))
    tgt = torch.randint(0, config.tgt_vocab_size, (batch_size, tgt_len))
    
    output = model(src, tgt)
    
    print(f"源输入形状: {src.shape}")
    print(f"目标输入形状: {tgt.shape}")
    print(f"输出形状: {output.shape}")
    assert output.shape == (batch_size, tgt_len, config.tgt_vocab_size)
    print("✓ Full Transformer 测试通过\n")


def test_generate():
    """测试生成功能"""
    print("=" * 60)
    print("测试: Generate (Inference)")
    print("=" * 60)
    
    config = TransformerConfig(
        d_model=512,
        num_heads=8,
        num_layers=2,
        d_ff=2048,
        src_vocab_size=1000,
        tgt_vocab_size=1000
    )
    
    model = Transformer(config)
    model.eval()
    
    batch_size = 1
    src_len = 10
    
    src = torch.randint(0, config.src_vocab_size, (batch_size, src_len))
    
    with torch.no_grad():
        generated = model.generate(src, max_len=20, start_token=1, end_token=2)
    
    print(f"源输入形状: {src.shape}")
    print(f"生成序列形状: {generated.shape}")
    print(f"生成序列: {generated[0].tolist()}")
    print("✓ Generate 测试通过\n")


if __name__ == "__main__":
    print("\n开始运行 Transformer 组件测试...\n")
    
    try:
        test_multihead_attention()
        test_feed_forward()
        test_encoder()
        test_decoder()
        test_full_transformer()
        test_generate()
        
        print("\n" + "=" * 60)
        print("所有测试通过！✓")
        print("=" * 60)
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
