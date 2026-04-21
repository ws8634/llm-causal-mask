"""
因果注意力模块
包含带因果掩码的多头注意力机制实现
"""

import warnings

# 尝试导入 PyTorch
TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    warnings.warn(
        "PyTorch 未安装。causal_attention 模块将提供简化实现，"
        "但无法进行实际的神经网络训练和推理。"
    )


if TORCH_AVAILABLE:
    class CausalMultiHeadAttention(nn.Module):
        """
        带因果掩码的多头注意力机制
        
        这是标准的 Transformer 自注意力机制，但添加了因果掩码，
        确保每个位置只能关注它之前的位置（包括自己）。
        """
        
        def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
            """
            Args:
                embed_dim: 嵌入维度，必须能被 num_heads 整除
                num_heads: 注意力头的数量
                dropout: dropout 概率
            """
            super().__init__()
            
            assert embed_dim % num_heads == 0, "embed_dim 必须能被 num_heads 整除"
            
            self.embed_dim = embed_dim
            self.num_heads = num_heads
            self.head_dim = embed_dim // num_heads
            
            # Q, K, V 的线性变换
            self.q_proj = nn.Linear(embed_dim, embed_dim)
            self.k_proj = nn.Linear(embed_dim, embed_dim)
            self.v_proj = nn.Linear(embed_dim, embed_dim)
            
            # 输出线性变换
            self.out_proj = nn.Linear(embed_dim, embed_dim)
            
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
            batch_size, seq_len, _ = x.shape
            
            # 计算 Q, K, V
            # 形状: (batch_size, seq_len, embed_dim)
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            
            # 拆分多头
            # 形状变化: (batch_size, seq_len, embed_dim) -> (batch_size, num_heads, seq_len, head_dim)
            q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            
            # 计算注意力分数
            # 形状: (batch_size, num_heads, seq_len, seq_len)
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
            
            # 应用因果掩码
            if mask is not None:
                # 将被掩码的位置设置为负无穷大，这样在 softmax 后就会变为 0
                attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
            
            # 计算注意力权重
            attn_weights = F.softmax(attn_scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            
            # 计算输出
            # 形状: (batch_size, num_heads, seq_len, head_dim)
            out = torch.matmul(attn_weights, v)
            
            # 合并多头
            # 形状变化: (batch_size, num_heads, seq_len, head_dim) -> (batch_size, seq_len, embed_dim)
            out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
            
            # 输出线性变换
            out = self.out_proj(out)
            
            return out
else:
    class CausalMultiHeadAttention:
        """
        带因果掩码的多头注意力机制（简化版，用于演示）
        
        当 PyTorch 不可用时，提供一个简化的实现，
        用于演示因果注意力的工作原理。
        """
        
        def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
            """
            Args:
                embed_dim: 嵌入维度，必须能被 num_heads 整除
                num_heads: 注意力头的数量
                dropout: dropout 概率（在此简化版本中忽略）
            """
            assert embed_dim % num_heads == 0, "embed_dim 必须能被 num_heads 整除"
            
            self.embed_dim = embed_dim
            self.num_heads = num_heads
            self.head_dim = embed_dim // num_heads
            
            print(f"[简化版 CausalMultiHeadAttention]")
            print(f"  - 嵌入维度: {embed_dim}")
            print(f"  - 注意力头数: {num_heads}")
            print(f"  - 每个头的维度: {self.head_dim}")
        
        def forward(self, x, mask=None):
            """
            简化的前向传播，仅用于演示
            
            Args:
                x: 输入列表，形状为 (batch_size, seq_len, embed_dim)
                mask: 注意力掩码
            
            Returns:
                输出列表
            """
            print("\n[CausalMultiHeadAttention 前向传播演示]")
            
            batch_size = len(x)
            seq_len = len(x[0])
            
            print(f"  输入形状: ({batch_size}, {seq_len}, {self.embed_dim})")
            
            if mask is not None:
                print(f"  已应用因果掩码")
                if hasattr(mask, 'shape'):
                    print(f"  掩码形状: {mask.shape}")
            
            print(f"\n  注意力计算过程:")
            print(f"    1. Q = x @ W_q (查询投影)")
            print(f"    2. K = x @ W_k (键投影)")
            print(f"    3. V = x @ W_v (值投影)")
            print(f"    4. 注意力分数 = Q @ K^T / sqrt(d_k)")
            print(f"    5. 应用因果掩码：未来位置设置为 -inf")
            print(f"    6. 注意力权重 = softmax(注意力分数)")
            print(f"    7. 输出 = 注意力权重 @ V")
            
            # 在简化版本中，我们只是返回输入的副本
            # 实际的神经网络计算需要 PyTorch
            return x
        
        def __call__(self, x, mask=None):
            return self.forward(x, mask)


def visualize_attention_pattern(seq_len: int, num_heads: int = 1):
    """
    可视化注意力模式
    
    展示因果注意力如何限制每个位置只能关注之前的位置。
    
    Args:
        seq_len: 序列长度
        num_heads: 注意力头数量
    """
    print("\n" + "=" * 60)
    print("因果注意力模式可视化")
    print("=" * 60)
    
    print(f"\n序列长度: {seq_len}")
    print(f"注意力头数: {num_heads}")
    
    print("\n每个位置可以关注的位置:")
    print("  - 位置 i 可以关注位置 0 到 i")
    print("  - 位置 i 不能关注位置 i+1 到 seq_len-1（未来位置）")
    
    print("\n注意力模式矩阵（行=查询位置，列=键位置）:")
    print("  ● = 可以关注，○ = 被掩码（不能关注）\n")
    
    # 打印表头
    print("     " + " ".join([f"j={j:2d}" for j in range(seq_len)]))
    print("   +" + "-" * (seq_len * 5))
    
    for i in range(seq_len):
        row = []
        for j in range(seq_len):
            if j <= i:
                row.append("  ●")  # 可以关注
            else:
                row.append("  ○")  # 被掩码
        row_str = "".join(row)
        print(f"i={i:2d} |{row_str}")
    
    print("\n" + "=" * 60)
    print("因果掩码的作用")
    print("=" * 60)
    
    print("""
因果掩码的核心作用：

1. **防止信息泄露**：
   - 在训练时，模型不能看到未来的 token
   - 这确保了模型在推理时的行为与训练时一致

2. **实现自回归生成**：
   - 生成第 i 个 token 时，只能使用 0 到 i-1 的 token
   - 每次生成一个 token，然后将其添加到输入中用于生成下一个

3. **数学实现**：
   - 注意力分数矩阵：shape = (batch, heads, seq_len, seq_len)
   - 因果掩码是下三角矩阵（包括对角线）
   - 将被掩码的位置设置为 -inf，softmax 后变为 0

示例：
  输入序列: [token0, token1, token2, token3]
  
  预测 token1 时：只能看到 [token0, token1]
  预测 token2 时：只能看到 [token0, token1, token2]
  预测 token3 时：能看到所有 token
""")


if __name__ == "__main__":
    print("=" * 60)
    print("因果注意力模块测试")
    print("=" * 60)
    
    if TORCH_AVAILABLE:
        print("\n✓ PyTorch 已安装，使用完整实现")
        
        # 测试参数
        embed_dim = 64
        num_heads = 4
        batch_size = 2
        seq_len = 5
        
        print(f"\n测试参数:")
        print(f"  - 嵌入维度: {embed_dim}")
        print(f"  - 注意力头数: {num_heads}")
        print(f"  - 批次大小: {batch_size}")
        print(f"  - 序列长度: {seq_len}")
        
        # 创建注意力层
        attn = CausalMultiHeadAttention(embed_dim, num_heads)
        
        # 创建模拟输入
        x = torch.randn(batch_size, seq_len, embed_dim)
        
        # 创建因果掩码
        from mask_utils import generate_causal_mask
        mask = generate_causal_mask(seq_len)
        
        print(f"\n输入形状: {x.shape}")
        print(f"掩码形状: {mask.shape}")
        
        # 前向传播
        with torch.no_grad():
            out = attn(x, mask)
        
        print(f"输出形状: {out.shape}")
        print(f"\n✓ 注意力层测试通过！")
        
    else:
        print("\n✗ PyTorch 未安装，使用简化实现")
        
        # 可视化注意力模式
        visualize_attention_pattern(seq_len=5, num_heads=4)
        
        # 创建简化版注意力层
        attn = CausalMultiHeadAttention(embed_dim=64, num_heads=4)
        
        # 创建模拟输入（列表形式）
        batch_size = 1
        seq_len = 3
        embed_dim = 8
        
        x = [[[float(i * embed_dim + j) for j in range(embed_dim)] 
              for i in range(seq_len)] 
             for _ in range(batch_size)]
        
        # 前向传播演示
        out = attn(x)
    
    print("\n" + "=" * 60)
    print("因果注意力模块测试完成")
    print("=" * 60)
