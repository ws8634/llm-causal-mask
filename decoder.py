"""
解码器模块
包含 Decoder 层和完整的 Decoder-Only 模型实现
"""

import warnings

# 尝试导入 PyTorch
TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    warnings.warn(
        "PyTorch 未安装。decoder 模块将提供简化实现，"
        "但无法进行实际的神经网络训练和推理。"
    )


if TORCH_AVAILABLE:
    class DecoderLayer(nn.Module):
        """
        Decoder 层，包含多头注意力和前馈神经网络
        
        这是标准的 Transformer Decoder 层，但只包含自注意力机制
        （没有交叉注意力，因为这是 Decoder-Only 模型）。
        """
        
        def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
            """
            Args:
                embed_dim: 嵌入维度
                num_heads: 注意力头的数量
                ff_dim: 前馈神经网络的隐藏层维度
                dropout: dropout 概率
            """
            super().__init__()
            
            # 导入因果注意力
            from causal_attention import CausalMultiHeadAttention
            self.self_attn = CausalMultiHeadAttention(embed_dim, num_heads, dropout)
            self.norm1 = nn.LayerNorm(embed_dim)
            
            # 前馈神经网络
            self.ffn = nn.Sequential(
                nn.Linear(embed_dim, ff_dim),
                nn.GELU(),
                nn.Linear(ff_dim, embed_dim),
                nn.Dropout(dropout)
            )
            self.norm2 = nn.LayerNorm(embed_dim)
            
            self.dropout = nn.Dropout(dropout)
            
        def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
            """
            Args:
                x: 输入张量，形状为 (batch_size, seq_len, embed_dim)
                mask: 注意力掩码，形状为 (1, 1, seq_len, seq_len)
                      或 (batch_size, 1, seq_len, seq_len)
            
            Returns:
                输出张量，形状为 (batch_size, seq_len, embed_dim)
            """
            # 自注意力机制（带残差连接和层归一化）
            attn_out = self.self_attn(x, mask)
            x = self.norm1(x + self.dropout(attn_out))
            
            # 前馈神经网络（带残差连接和层归一化）
            ffn_out = self.ffn(x)
            x = self.norm2(x + ffn_out)
            
            return x
    
    
    class SimpleDecoderOnlyModel(nn.Module):
        """
        简单的 Decoder-Only 模型，类似 GPT 结构
        
        这是一个简化版的 GPT 风格模型，包含：
        - 词嵌入层
        - 位置嵌入层
        - 多层 Decoder（带因果注意力）
        - 输出层（预测下一个 token）
        """
        
        def __init__(
            self,
            vocab_size: int,
            embed_dim: int,
            num_heads: int,
            num_layers: int,
            ff_dim: int,
            max_seq_len: int = 512,
            dropout: float = 0.1
        ):
            """
            Args:
                vocab_size: 词表大小
                embed_dim: 嵌入维度
                num_heads: 注意力头的数量
                num_layers: Decoder 层的数量
                ff_dim: 前馈神经网络的隐藏层维度
                max_seq_len: 最大序列长度
                dropout: dropout 概率
            """
            super().__init__()
            
            self.vocab_size = vocab_size
            self.embed_dim = embed_dim
            self.max_seq_len = max_seq_len
            
            # 词嵌入
            self.token_embedding = nn.Embedding(vocab_size, embed_dim)
            
            # 位置嵌入
            self.position_embedding = nn.Embedding(max_seq_len, embed_dim)
            
            # Decoder 层
            self.layers = nn.ModuleList([
                DecoderLayer(embed_dim, num_heads, ff_dim, dropout)
                for _ in range(num_layers)
            ])
            
            self.dropout = nn.Dropout(dropout)
            
            # 输出层
            self.ln_f = nn.LayerNorm(embed_dim)
            self.head = nn.Linear(embed_dim, vocab_size, bias=False)
            
            # 初始化权重
            self.apply(self._init_weights)
            
        def _init_weights(self, module):
            """
            初始化权重
            
            参考 GPT 的权重初始化方式
            """
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                
        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
            """
            Args:
                input_ids: 输入 token IDs，形状为 (batch_size, seq_len)
                attention_mask: 注意力掩码（可选），形状为 (batch_size, seq_len)，
                                其中 1 表示有效 token，0 表示 padding
            
            Returns:
                输出 logits，形状为 (batch_size, seq_len, vocab_size)
            """
            from mask_utils import generate_causal_mask, combine_masks, generate_padding_mask
            
            batch_size, seq_len = input_ids.shape
            
            # 生成位置编码
            position_ids = torch.arange(0, seq_len, dtype=torch.long, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
            
            # 计算嵌入
            token_embeds = self.token_embedding(input_ids)
            position_embeds = self.position_embedding(position_ids)
            
            x = token_embeds + position_embeds
            x = self.dropout(x)
            
            # 生成因果掩码
            causal_mask = generate_causal_mask(seq_len, input_ids.device)
            
            # 可选：合并 padding 掩码
            if attention_mask is not None:
                padding_mask = generate_padding_mask(attention_mask)
                causal_mask = combine_masks(causal_mask, padding_mask)
            
            # 通过 Decoder 层
            for layer in self.layers:
                x = layer(x, causal_mask)
            
            # 层归一化和输出
            x = self.ln_f(x)
            logits = self.head(x)
            
            return logits
else:
    class DecoderLayer:
        """
        Decoder 层（简化版，用于演示）
        
        当 PyTorch 不可用时，提供一个简化的实现。
        """
        
        def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
            """
            Args:
                embed_dim: 嵌入维度
                num_heads: 注意力头的数量
                ff_dim: 前馈神经网络的隐藏层维度
                dropout: dropout 概率（在此简化版本中忽略）
            """
            self.embed_dim = embed_dim
            self.num_heads = num_heads
            self.ff_dim = ff_dim
            
            print(f"[简化版 DecoderLayer]")
            print(f"  - 嵌入维度: {embed_dim}")
            print(f"  - 注意力头数: {num_heads}")
            print(f"  - 前馈维度: {ff_dim}")
        
        def forward(self, x, mask=None):
            """
            简化的前向传播，仅用于演示
            """
            print("\n[DecoderLayer 前向传播演示]")
            print("  1. 因果自注意力（带残差连接和层归一化）")
            print("  2. 前馈神经网络（带残差连接和层归一化）")
            return x
        
        def __call__(self, x, mask=None):
            return self.forward(x, mask)
    
    
    class SimpleDecoderOnlyModel:
        """
        简单的 Decoder-Only 模型（简化版，用于演示）
        """
        
        def __init__(
            self,
            vocab_size: int,
            embed_dim: int,
            num_heads: int,
            num_layers: int,
            ff_dim: int,
            max_seq_len: int = 512,
            dropout: float = 0.1
        ):
            """
            Args:
                vocab_size: 词表大小
                embed_dim: 嵌入维度
                num_heads: 注意力头的数量
                num_layers: Decoder 层的数量
                ff_dim: 前馈神经网络的隐藏层维度
                max_seq_len: 最大序列长度
                dropout: dropout 概率
            """
            self.vocab_size = vocab_size
            self.embed_dim = embed_dim
            self.max_seq_len = max_seq_len
            self.num_layers = num_layers
            
            print(f"[简化版 SimpleDecoderOnlyModel]")
            print(f"  - 词表大小: {vocab_size}")
            print(f"  - 嵌入维度: {embed_dim}")
            print(f"  - 注意力头数: {num_heads}")
            print(f"  - Decoder 层数: {num_layers}")
            print(f"  - 前馈维度: {ff_dim}")
            print(f"  - 最大序列长度: {max_seq_len}")
        
        def forward(self, input_ids, attention_mask=None):
            """
            简化的前向传播，仅用于演示
            """
            print("\n[SimpleDecoderOnlyModel 前向传播演示]")
            print(f"  输入形状: ({len(input_ids)}, {len(input_ids[0])})")
            print("  1. 词嵌入 + 位置嵌入")
            print("  2. 多层 Decoder（带因果注意力）")
            print("  3. 输出层（预测下一个 token）")
            
            # 返回模拟的 logits
            batch_size = len(input_ids)
            seq_len = len(input_ids[0])
            return [[[0.0 for _ in range(self.vocab_size)] 
                     for _ in range(seq_len)] 
                    for _ in range(batch_size)]
        
        def __call__(self, input_ids, attention_mask=None):
            return self.forward(input_ids, attention_mask)
        
        def eval(self):
            """设置为评估模式"""
            print("\n[模型设置为评估模式]")
            return self
        
        def train(self, mode=True):
            """设置为训练模式"""
            print(f"\n[模型设置为{'训练' if mode else '评估'}模式]")
            return self


def visualize_decoder_architecture(num_layers: int = 3):
    """
    可视化 Decoder-Only 模型架构
    
    Args:
        num_layers: Decoder 层数
    """
    print("\n" + "=" * 60)
    print("Decoder-Only 模型架构（GPT 风格）")
    print("=" * 60)
    
    print("""
模型结构:

  ┌─────────────────────────────────────────────────────┐
  │                    输出层 (Head)                      │
  │         形状: (batch, seq_len, vocab_size)           │
  └───────────────────────┬─────────────────────────────┘
                          │
  ┌───────────────────────▼─────────────────────────────┐
  │                  层归一化 (LayerNorm)                │
  └───────────────────────┬─────────────────────────────┘
                          │
  ┌───────────────────────▼─────────────────────────────┐
  │              Decoder 层 x N (堆叠)                   │
  │  ┌─────────────────────────────────────────────┐    │
  │  │  1. 因果自注意力 + 残差连接 + 层归一化        │    │
  │  │  2. 前馈网络 + 残差连接 + 层归一化            │    │
  │  └─────────────────────────────────────────────┘    │
  └───────────────────────┬─────────────────────────────┘
                          │
  ┌───────────────────────▼─────────────────────────────┐
  │          词嵌入 + 位置嵌入 + Dropout                 │
  │  词嵌入: (vocab_size, embed_dim)                     │
  │  位置嵌入: (max_seq_len, embed_dim)                  │
  └───────────────────────┬─────────────────────────────┘
                          │
  ┌───────────────────────▼─────────────────────────────┐
  │                    输入 token IDs                     │
  │              形状: (batch, seq_len)                  │
  └─────────────────────────────────────────────────────┘
""")
    
    print("=" * 60)
    print("因果掩码的关键作用")
    print("=" * 60)
    
    print("""
在每个 Decoder 层的自注意力机制中：

1. **训练阶段**：
   - 输入完整序列，模型预测每个位置的下一个 token
   - 因果掩码确保位置 i 只能看到 0 到 i 的位置
   - 这防止了信息泄露（模型不能"偷看"未来的 token）

2. **推理阶段**：
   - 自回归生成：每次生成一个 token
   - 生成位置 i 时，输入是 0 到 i-1 的 token
   - 因果掩码确保与训练时的行为一致

3. **数学实现**：
   注意力分数 = Q @ K^T / sqrt(d_k)
   
   应用因果掩码后：
   - 对于 j > i 的位置：注意力分数 = -inf
   - Softmax 后：注意力权重 = 0
   - 输出不受这些位置的影响
""")


if __name__ == "__main__":
    print("=" * 60)
    print("解码器模块测试")
    print("=" * 60)
    
    if TORCH_AVAILABLE:
        print("\n✓ PyTorch 已安装，使用完整实现")
        
        # 模型参数
        vocab_size = 100
        embed_dim = 64
        num_heads = 4
        num_layers = 2
        ff_dim = 256
        max_seq_len = 128
        
        print(f"\n模型参数:")
        print(f"  - 词表大小: {vocab_size}")
        print(f"  - 嵌入维度: {embed_dim}")
        print(f"  - 注意力头数: {num_heads}")
        print(f"  - Decoder 层数: {num_layers}")
        print(f"  - 前馈维度: {ff_dim}")
        print(f"  - 最大序列长度: {max_seq_len}")
        
        # 创建模型
        model = SimpleDecoderOnlyModel(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            ff_dim=ff_dim,
            max_seq_len=max_seq_len
        )
        
        # 创建输入
        import torch
        batch_size = 2
        seq_len = 5
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
        
        print(f"\n输入形状: {input_ids.shape}")
        
        # 前向传播
        with torch.no_grad():
            logits = model(input_ids)
        
        print(f"输出 logits 形状: {logits.shape}")
        print(f"\n✓ 模型测试通过！")
        
    else:
        print("\n✗ PyTorch 未安装，使用简化实现")
        
        # 可视化模型架构
        visualize_decoder_architecture(num_layers=2)
        
        # 创建简化版模型
        model = SimpleDecoderOnlyModel(
            vocab_size=100,
            embed_dim=64,
            num_heads=4,
            num_layers=2,
            ff_dim=256,
            max_seq_len=128
        )
        
        # 创建模拟输入
        input_ids = [[10, 20, 30, 40]]
        
        # 前向传播演示
        logits = model(input_ids)
    
    print("\n" + "=" * 60)
    print("解码器模块测试完成")
    print("=" * 60)
