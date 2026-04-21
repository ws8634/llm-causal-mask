"""
文本生成模块
包含自回归文本生成函数和相关辅助函数
"""

import warnings

# 尝试导入 PyTorch
TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    warnings.warn(
        "PyTorch 未安装。generation 模块将提供简化实现，"
        "但无法进行实际的文本生成。"
    )


if TORCH_AVAILABLE:
    def generate_text(
        model,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = None,
        top_p: float = None,
        do_sample: bool = True,
        pad_token_id: int = None,
        eos_token_id: int = None
    ) -> torch.Tensor:
        """
        自回归文本生成
        
        实现标准的自回归生成策略，支持多种采样方法。
        
        Args:
            model: Decoder-Only 模型
            input_ids: 输入 token IDs，形状为 (batch_size, seq_len)
            max_new_tokens: 最大生成 token 数
            temperature: 温度参数，控制生成的随机性
                         - 较小的值：更确定性的生成
                         - 较大的值：更多样化的生成
            top_k: Top-K 采样，只从前 k 个最可能的 token 中采样
                   - 如果为 None，则不使用 Top-K 采样
            top_p: Nucleus 采样，只从概率质量 >= top_p 的最小 token 集合中采样
                   - 如果为 None，则不使用 Nucleus 采样
            do_sample: 是否使用采样（True）或贪婪解码（False）
            pad_token_id: padding token ID（可选）
            eos_token_id: 结束 token ID（可选），如果生成则停止
        
        Returns:
            生成的 token IDs，形状为 (batch_size, seq_len + max_new_tokens)
        """
        model.eval()
        
        # 记录当前生成的序列
        generated = input_ids.clone()
        
        # 记录哪些序列已经完成（生成了 eos_token）
        if eos_token_id is not None:
            finished = torch.zeros(generated.size(0), dtype=torch.bool, device=generated.device)
        else:
            finished = None
        
        with torch.no_grad():
            for step in range(max_new_tokens):
                # 如果所有序列都已完成，提前停止
                if finished is not None and finished.all():
                    break
                
                # 如果序列太长，截断到模型的最大序列长度
                if generated.size(1) > model.max_seq_len:
                    generated = generated[:, -model.max_seq_len:]
                
                # 前向传播
                logits = model(generated)
                
                # 取最后一个位置的 logits
                next_token_logits = logits[:, -1, :]
                
                # 应用温度
                if temperature != 1.0:
                    next_token_logits = next_token_logits / temperature
                
                # Top-K 采样
                if top_k is not None and top_k > 0:
                    indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    next_token_logits[indices_to_remove] = float('-inf')
                
                # Top-P (Nucleus) 采样
                if top_p is not None and top_p < 1.0:
                    # 对 logits 进行排序
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    # 移除累积概率超过 top_p 的 token
                    sorted_indices_to_remove = cumulative_probs > top_p
                    
                    # 保留至少一个 token
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    # 将这些 token 的 logits 设置为 -inf
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    next_token_logits[indices_to_remove] = float('-inf')
                
                # 选择下一个 token
                if do_sample:
                    # 采样
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    # 贪婪解码：选择概率最大的 token
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                # 处理已完成的序列
                if finished is not None:
                    # 对于已完成的序列，使用 pad_token 或保持原样
                    if pad_token_id is not None:
                        next_token = torch.where(finished.unsqueeze(1), 
                                                 torch.full_like(next_token, pad_token_id), 
                                                 next_token)
                    
                    # 检查是否有新的序列完成
                    if eos_token_id is not None:
                        just_finished = (next_token.squeeze(1) == eos_token_id)
                        finished = finished | just_finished
                
                # 追加到生成的序列中
                generated = torch.cat([generated, next_token], dim=-1)
        
        return generated
else:
    def generate_text(
        model,
        input_ids,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = None,
        top_p: float = None,
        do_sample: bool = True,
        pad_token_id: int = None,
        eos_token_id: int = None
    ):
        """
        自回归文本生成（简化版，用于演示）
        
        当 PyTorch 不可用时，提供一个简化的实现。
        """
        print("\n" + "=" * 60)
        print("自回归文本生成演示")
        print("=" * 60)
        
        print(f"\n输入 token IDs: {input_ids}")
        print(f"最大生成 token 数: {max_new_tokens}")
        print(f"温度: {temperature}")
        print(f"Top-K: {top_k}")
        print(f"Top-P: {top_p}")
        print(f"使用采样: {do_sample}")
        
        print("""
自回归生成过程：

1. 初始输入: [token0, token1, token2, ...]
   
2. 第一次迭代:
   - 输入: [token0, token1, token2, ...]
   - 模型预测下一个 token
   - 输出: [token0, token1, token2, ..., tokenN]
   
3. 第二次迭代:
   - 输入: [token0, token1, token2, ..., tokenN]
   - 模型预测下一个 token
   - 输出: [token0, token1, token2, ..., tokenN, tokenN+1]
   
4. 重复直到生成 max_new_tokens 个 token 或遇到 eos_token

关键：因果掩码确保每个位置只能看到之前的位置
""")
        
        # 返回模拟的生成结果
        # 简单地复制输入并添加一些随机 token
        import random
        random.seed(42)
        
        generated = [row.copy() for row in input_ids]
        
        for _ in range(max_new_tokens):
            for i in range(len(generated)):
                # 生成一个随机 token（模拟）
                random_token = random.randint(0, model.vocab_size - 1)
                generated[i].append(random_token)
        
        print(f"\n[模拟生成结果]")
        print(f"生成的 token IDs: {generated}")
        print(f"生成的序列长度: {len(generated[0])}")
        
        return generated


def visualize_generation_process(seq_len: int = 4, max_new_tokens: int = 3):
    """
    可视化自回归生成过程
    
    Args:
        seq_len: 初始序列长度
        max_new_tokens: 生成的 token 数
    """
    print("\n" + "=" * 60)
    print("自回归生成过程可视化")
    print("=" * 60)
    
    print(f"\n初始序列长度: {seq_len}")
    print(f"需要生成的 token 数: {max_new_tokens}")
    
    # 创建初始序列
    initial_tokens = [f"t{i}" for i in range(seq_len)]
    
    print(f"\n初始输入: {initial_tokens}")
    
    print("\n生成步骤：")
    print("-" * 60)
    
    current_tokens = initial_tokens.copy()
    
    for step in range(max_new_tokens):
        print(f"\n步骤 {step + 1}:")
        print(f"  输入: {current_tokens}")
        
        # 可视化因果掩码的作用
        current_len = len(current_tokens)
        print(f"  因果掩码（当前序列长度: {current_len}）:")
        print(f"    每个位置只能看到之前的位置")
        
        # 可视化注意力范围
        for i in range(current_len):
            visible = current_tokens[:i+1]
            hidden = current_tokens[i+1:] if i+1 < current_len else []
            
            if hidden:
                print(f"    位置 {i} ({current_tokens[i]}): 可见 {visible}, 不可见 {hidden}")
            else:
                print(f"    位置 {i} ({current_tokens[i]}): 可见 {visible}")
        
        # 生成新 token
        new_token = f"t{seq_len + step}"
        current_tokens.append(new_token)
        
        print(f"  预测的新 token: {new_token}")
        print(f"  更新后的序列: {current_tokens}")
    
    print("\n" + "-" * 60)
    print(f"\n最终生成的序列: {current_tokens}")
    print(f"总长度: {len(current_tokens)}")
    
    print("""
因果掩码的关键作用：

在每个生成步骤中：
- 预测下一个 token 时，模型只能看到已经生成的 token
- 这确保了训练和推理时的行为一致
- 没有因果掩码，模型可能会"偷看"未来的 token

示例：
  生成 t4 时，模型只能看到 [t0, t1, t2, t3]
  生成 t5 时，模型只能看到 [t0, t1, t2, t3, t4]
  生成 t6 时，模型只能看到 [t0, t1, t2, t3, t4, t5]
""")


def explain_sampling_strategies():
    """
    解释不同的采样策略
    """
    print("\n" + "=" * 60)
    print("文本生成采样策略")
    print("=" * 60)
    
    print("""
1. 贪婪解码 (Greedy Decoding)
   - 策略：选择概率最大的 token
   - 参数：do_sample=False
   - 特点：
     ✓ 确定性高，每次生成相同的结果
     ✓ 计算简单
     ✗ 可能导致重复和单调的输出
     ✗ 可能错过更好的整体序列

2. Top-K 采样
   - 策略：只从前 K 个最可能的 token 中采样
   - 参数：top_k=50（典型值）
   - 特点：
     ✓ 限制了选择范围，减少低概率 token
     ✓ 增加了多样性
     ✗ K 值固定，不适应不同的概率分布

3. Top-P (Nucleus) 采样
   - 策略：从概率质量 >= P 的最小 token 集合中采样
   - 参数：top_p=0.9（典型值）
   - 特点：
     ✓ 动态调整候选集合大小
     ✓ 概率分布集中时，候选集小；分散时，候选集大
     ✓ 是目前最常用的采样策略

4. 温度参数 (Temperature)
   - 作用：调整概率分布的尖锐程度
   - 公式：logits = logits / temperature
   - 特点：
     - temperature < 1.0：概率分布更尖锐，更确定性
     - temperature > 1.0：概率分布更平坦，更多样化
     - temperature = 1.0：原始概率分布

典型配置：
  - 确定性生成：do_sample=False
  - 平衡多样性：do_sample=True, top_p=0.9, temperature=0.7
  - 高多样性：do_sample=True, top_p=0.95, temperature=1.0
  - 低随机性：do_sample=True, top_k=10, temperature=0.5
""")


if __name__ == "__main__":
    print("=" * 60)
    print("文本生成模块测试")
    print("=" * 60)
    
    if TORCH_AVAILABLE:
        print("\n✓ PyTorch 已安装，使用完整实现")
        
        # 导入模型
        from decoder import SimpleDecoderOnlyModel
        
        # 模型参数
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
        
        # 创建输入
        input_seq_len = 4
        input_ids = torch.randint(0, vocab_size, (1, input_seq_len))
        
        print(f"\n输入 token IDs: {input_ids[0].tolist()}")
        print(f"输入序列长度: {input_seq_len}")
        
        # 测试生成
        max_new_tokens = 8
        
        print(f"\n测试生成（max_new_tokens={max_new_tokens}）:")
        
        # 贪婪解码
        print("\n1. 贪婪解码:")
        generated_greedy = generate_text(
            model=model,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )
        print(f"   生成的序列: {generated_greedy[0].tolist()}")
        print(f"   序列长度: {generated_greedy.size(1)}")
        
        # Top-P 采样
        print("\n2. Top-P 采样 (top_p=0.9, temperature=0.7):")
        generated_topp = generate_text(
            model=model,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=0.9,
            temperature=0.7
        )
        print(f"   生成的序列: {generated_topp[0].tolist()}")
        print(f"   序列长度: {generated_topp.size(1)}")
        
        print("\n✓ 文本生成测试通过！")
        
    else:
        print("\n✗ PyTorch 未安装，使用简化实现")
        
        # 可视化生成过程
        visualize_generation_process(seq_len=4, max_new_tokens=3)
        
        # 解释采样策略
        explain_sampling_strategies()
        
        # 创建简化版模型
        from decoder import SimpleDecoderOnlyModel
        
        model = SimpleDecoderOnlyModel(
            vocab_size=100,
            embed_dim=64,
            num_heads=4,
            num_layers=2,
            ff_dim=256,
            max_seq_len=128
        )
        
        # 测试简化版生成
        input_ids = [[10, 20, 30, 40]]
        
        generated = generate_text(
            model=model,
            input_ids=input_ids,
            max_new_tokens=5,
            do_sample=True,
            top_p=0.9
        )
    
    print("\n" + "=" * 60)
    print("文本生成模块测试完成")
    print("=" * 60)
