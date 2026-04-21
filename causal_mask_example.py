import torch
import torch.nn as nn
import torch.nn.functional as F


def generate_causal_mask(seq_len: int, device: torch.device = None) -> torch.Tensor:
    """
    生成因果下三角掩码
    
    对于自回归模型，每个位置只能看到它之前的位置（包括自己），
    不能看到未来的位置。
    
    Args:
        seq_len: 序列长度
        device: 设备
    
    Returns:
        形状为 (1, 1, seq_len, seq_len) 的掩码张量，
        其中 1 表示可见，0 表示被掩码（不可见）
    """
    # 创建下三角矩阵（包括对角线）
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    
    # 扩展为 4D 张量以匹配注意力分数的形状
    # 形状: (1, 1, seq_len, seq_len)
    mask = mask.unsqueeze(0).unsqueeze(0)
    
    return mask


class CausalMultiHeadAttention(nn.Module):
    """
    带因果掩码的多头注意力机制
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


class DecoderLayer(nn.Module):
    """
    Decoder 层，包含多头注意力和前馈神经网络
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
            attention_mask: 注意力掩码（可选），形状为 (batch_size, seq_len)
        
        Returns:
            输出 logits，形状为 (batch_size, seq_len, vocab_size)
        """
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
            # 将 attention_mask 扩展为 4D 以匹配因果掩码
            # 形状: (batch_size, 1, 1, seq_len)
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            # 与因果掩码合并
            causal_mask = causal_mask * attention_mask
        
        # 通过 Decoder 层
        for layer in self.layers:
            x = layer(x, causal_mask)
        
        # 层归一化和输出
        x = self.ln_f(x)
        logits = self.head(x)
        
        return logits


def generate_text(
    model: SimpleDecoderOnlyModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = None
) -> torch.Tensor:
    """
    自回归文本生成
    
    Args:
        model: Decoder-Only 模型
        input_ids: 输入 token IDs，形状为 (batch_size, seq_len)
        max_new_tokens: 最大生成 token 数
        temperature: 温度参数，控制生成的随机性
        top_k: Top-K 采样，只从前 k 个最可能的 token 中采样
    
    Returns:
        生成的 token IDs，形状为 (batch_size, seq_len + max_new_tokens)
    """
    model.eval()
    
    # 记录当前生成的序列
    generated = input_ids.clone()
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # 如果序列太长，截断到模型的最大序列长度
            if generated.size(1) > model.max_seq_len:
                generated = generated[:, -model.max_seq_len:]
            
            # 前向传播
            logits = model(generated)
            
            # 取最后一个位置的 logits
            next_token_logits = logits[:, -1, :] / temperature
            
            # Top-K 采样
            if top_k is not None and top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')
            
            # 计算概率并采样
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # 追加到生成的序列中
            generated = torch.cat([generated, next_token], dim=-1)
    
    return generated


def test_causal_mask():
    """
    测试因果掩码的生成和应用
    """
    print("=" * 60)
    print("测试 1: 因果掩码生成")
    print("=" * 60)
    
    # 测试掩码生成
    seq_len = 5
    mask = generate_causal_mask(seq_len)
    
    print(f"\n序列长度: {seq_len}")
    print(f"掩码形状: {mask.shape}")
    print(f"\n因果掩码（1 表示可见，0 表示不可见）:")
    print(mask.squeeze().numpy())
    
    # 验证掩码是否为下三角矩阵
    expected_mask = torch.tril(torch.ones(seq_len, seq_len))
    assert torch.all(mask.squeeze() == expected_mask), "掩码生成错误！"
    print("\n✓ 掩码生成正确：是下三角矩阵")
    
    print("\n" + "=" * 60)
    print("测试 2: 注意力掩码应用验证")
    print("=" * 60)
    
    # 验证掩码是否能正确屏蔽未来位置
    batch_size = 2
    num_heads = 2
    head_dim = 4
    
    # 创建模拟的注意力分数
    attn_scores = torch.randn(batch_size, num_heads, seq_len, seq_len)
    
    # 应用掩码
    masked_attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
    
    print(f"\n原始注意力分数形状: {attn_scores.shape}")
    print(f"掩码后注意力分数形状: {masked_attn_scores.shape}")
    
    # 验证被掩码的位置是否为 -inf
    for i in range(seq_len):
        for j in range(i + 1, seq_len):  # j > i 的位置应该被掩码
            assert masked_attn_scores[0, 0, i, j] == float('-inf'), f"位置 ({i}, {j}) 未被正确掩码！"
    
    print("\n✓ 掩码应用正确：未来位置（j > i）被设置为 -inf")
    
    # 验证 softmax 后被掩码的位置是否为 0
    attn_weights = F.softmax(masked_attn_scores, dim=-1)
    
    for i in range(seq_len):
        for j in range(i + 1, seq_len):
            assert abs(attn_weights[0, 0, i, j] - 0.0) < 1e-6, f"位置 ({i}, {j}) 在 softmax 后不为 0！"
    
    print("✓ Softmax 验证正确：被掩码位置的注意力权重为 0")
    
    # 验证每行的注意力权重之和是否为 1
    row_sums = attn_weights[0, 0].sum(dim=-1)
    expected_sums = torch.ones(seq_len)
    assert torch.all(torch.abs(row_sums - expected_sums) < 1e-6), "注意力权重之和不为 1！"
    print("✓ 注意力权重验证正确：每行权重之和为 1")
    
    print("\n" + "=" * 60)
    print("测试 3: 自回归文本生成")
    print("=" * 60)
    
    # 设置模型参数
    vocab_size = 100
    embed_dim = 64
    num_heads = 4
    num_layers = 2
    ff_dim = 256
    max_seq_len = 128
    
    # 创建模型
    model = SimpleDecoderOnlyModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        ff_dim=ff_dim,
        max_seq_len=max_seq_len
    )
    
    print(f"\n模型参数:")
    print(f"  - 词表大小: {vocab_size}")
    print(f"  - 嵌入维度: {embed_dim}")
    print(f"  - 注意力头数: {num_heads}")
    print(f"  - Decoder 层数: {num_layers}")
    print(f"  - 前馈维度: {ff_dim}")
    print(f"  - 最大序列长度: {max_seq_len}")
    
    # 创建输入
    batch_size = 1
    input_seq_len = 4
    input_ids = torch.randint(0, vocab_size, (batch_size, input_seq_len))
    
    print(f"\n输入 token IDs: {input_ids[0].tolist()}")
    print(f"输入序列长度: {input_seq_len}")
    
    # 测试前向传播
    print("\n测试前向传播...")
    with torch.no_grad():
        logits = model(input_ids)
    
    print(f"输出 logits 形状: {logits.shape}")  # 应该是 (1, 4, 100)
    assert logits.shape == (batch_size, input_seq_len, vocab_size), f"Logits 形状错误，期望 (1, 4, 100)，得到 {logits.shape}"
    print("✓ 前向传播正确")
    
    # 测试自回归生成
    print("\n测试自回归文本生成...")
    max_new_tokens = 8
    
    generated = generate_text(
        model=model,
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        temperature=1.0,
        top_k=10
    )
    
    print(f"生成的 token IDs: {generated[0].tolist()}")
    print(f"生成的序列长度: {generated.size(1)}")  # 应该是 4 + 8 = 12
    assert generated.size(1) == input_seq_len + max_new_tokens, f"生成序列长度错误，期望 {input_seq_len + max_new_tokens}，得到 {generated.size(1)}"
    print("✓ 自回归生成正确")
    
    # 验证生成的前几个 token 是否与输入相同
    assert torch.all(generated[:, :input_seq_len] == input_ids), "生成的前几个 token 与输入不同！"
    print("✓ 生成验证正确：前半部分与输入一致")
    
    print("\n" + "=" * 60)
    print("测试 4: 因果约束验证（关键测试）")
    print("=" * 60)
    
    print("\n验证因果掩码是否真的阻止了模型看到未来位置...")
    
    # 创建一个测试：修改序列中的某个 token，观察哪些位置的输出会改变
    # 如果因果掩码正确，只有修改位置之后的位置输出会改变
    
    # 创建两个几乎相同的输入，只有第 2 个 token 不同
    input1 = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
    input2 = torch.tensor([[10, 99, 30, 40]], dtype=torch.long)  # 只有第 2 个 token 不同
    
    print(f"\n输入 1: {input1[0].tolist()}")
    print(f"输入 2: {input2[0].tolist()}")
    print("注意：只有第 2 个 token（索引 1）不同")
    
    # 前向传播
    with torch.no_grad():
        logits1 = model(input1)
        logits2 = model(input2)
    
    # 计算每个位置的差异
    diff = torch.abs(logits1 - logits2).mean(dim=-1)[0]
    
    print(f"\n每个位置的输出差异（平均值）:")
    for i in range(4):
        print(f"  位置 {i}: {diff[i].item():.6f}")
    
    # 验证：位置 0 应该相同（因为它只依赖于自己）
    # 位置 1, 2, 3 应该不同（因为它们依赖于位置 1）
    
    print("\n因果约束验证:")
    
    # 位置 0 不应该依赖于位置 1（未来位置）
    # 但实际上，在自回归模型中，每个位置 i 可以看到 0 到 i 的位置
    # 所以位置 0 只能看到自己，不应该受到位置 1 变化的影响
    # 位置 1 可以看到 0 和 1，会受到位置 1 变化的影响
    # 位置 2 可以看到 0, 1, 2，会受到位置 1 变化的影响
    # 位置 3 可以看到 0, 1, 2, 3，会受到位置 1 变化的影响
    
    if diff[0] < 1e-5:
        print("✓ 位置 0 输出相同：正确，位置 0 只依赖于自己，不受位置 1 变化的影响")
    else:
        print("✗ 位置 0 输出不同：可能存在问题，位置 0 不应该依赖于未来位置")
    
    if diff[1] > 1e-5:
        print("✓ 位置 1 输出不同：正确，位置 1 依赖于自己")
    else:
        print("✗ 位置 1 输出相同：可能存在问题")
    
    if diff[2] > 1e-5:
        print("✓ 位置 2 输出不同：正确，位置 2 依赖于位置 1")
    else:
        print("✗ 位置 2 输出相同：可能存在问题")
    
    if diff[3] > 1e-5:
        print("✓ 位置 3 输出不同：正确，位置 3 依赖于位置 1")
    else:
        print("✗ 位置 3 输出相同：可能存在问题")
    
    print("\n" + "=" * 60)
    print("所有测试完成！")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    # 设置随机种子以确保可复现性
    torch.manual_seed(42)
    
    # 运行所有测试
    test_causal_mask()
