"""
掩码工具模块
包含因果掩码生成和相关辅助函数
"""

import sys
import warnings

# 尝试导入 PyTorch，如果没有则提供兼容性
TORCH_AVAILABLE = False
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    warnings.warn(
        "PyTorch 未安装。mask_utils 模块将使用纯 Python 实现，"
        "但无法运行完整的神经网络训练。"
    )


def generate_causal_mask(seq_len: int, device: 'torch.device' = None):
    """
    生成因果下三角掩码
    
    对于自回归模型，每个位置只能看到它之前的位置（包括自己），
    不能看到未来的位置。
    
    Args:
        seq_len: 序列长度
        device: 设备（仅 PyTorch 可用时使用）
    
    Returns:
        形状为 (1, 1, seq_len, seq_len) 的掩码张量，
        其中 1 表示可见，0 表示被掩码（不可见）
    """
    if TORCH_AVAILABLE:
        # 创建下三角矩阵（包括对角线）
        if device is None:
            device = torch.device('cpu')
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        
        # 扩展为 4D 张量以匹配注意力分数的形状
        # 形状: (1, 1, seq_len, seq_len)
        mask = mask.unsqueeze(0).unsqueeze(0)
        
        return mask
    else:
        # 纯 Python 实现，使用列表
        # 创建下三角矩阵
        mask = [[1.0 if j <= i else 0.0 for j in range(seq_len)] for i in range(seq_len)]
        
        # 扩展为 4D 结构
        # 形状: (1, 1, seq_len, seq_len)
        return [[mask]]


def generate_padding_mask(attention_mask):
    """
    生成 padding 掩码
    
    Args:
        attention_mask: 注意力掩码，形状为 (batch_size, seq_len)，
                        其中 1 表示有效 token，0 表示 padding
    
    Returns:
        形状为 (batch_size, 1, 1, seq_len) 的 padding 掩码
    """
    if TORCH_AVAILABLE:
        # 将 attention_mask 扩展为 4D 以匹配因果掩码
        # 形状: (batch_size, 1, 1, seq_len)
        return attention_mask.unsqueeze(1).unsqueeze(2)
    else:
        # 纯 Python 实现
        batch_size = len(attention_mask)
        seq_len = len(attention_mask[0])
        
        # 扩展为 4D 结构
        padding_mask = []
        for i in range(batch_size):
            batch_mask = []
            for _ in range(1):  # 头维度
                head_mask = []
                for _ in range(1):  # 查询维度
                    # 复制 attention_mask
                    seq_mask = attention_mask[i].copy()
                    head_mask.append(seq_mask)
                batch_mask.append(head_mask)
            padding_mask.append(batch_mask)
        
        return padding_mask


def combine_masks(causal_mask, padding_mask=None):
    """
    合并因果掩码和 padding 掩码
    
    Args:
        causal_mask: 因果掩码，形状为 (1, 1, seq_len, seq_len)
        padding_mask: padding 掩码，形状为 (batch_size, 1, 1, seq_len)
    
    Returns:
        合并后的掩码
    """
    if TORCH_AVAILABLE:
        if padding_mask is None:
            return causal_mask
        else:
            # 广播相乘
            return causal_mask * padding_mask
    else:
        # 纯 Python 实现
        if padding_mask is None:
            return causal_mask
        
        batch_size = len(padding_mask)
        seq_len = len(causal_mask[0][0])
        
        combined = []
        for b in range(batch_size):
            batch_combined = []
            for h in range(len(causal_mask[0])):
                head_combined = []
                for i in range(seq_len):
                    row_combined = []
                    for j in range(seq_len):
                        # 只有当因果掩码和 padding 掩码都为 1 时才可见
                        causal_val = causal_mask[0][h][i][j]
                        padding_val = padding_mask[b][0][0][j]
                        row_combined.append(1.0 if (causal_val > 0 and padding_val > 0) else 0.0)
                    head_combined.append(row_combined)
                batch_combined.append(head_combined)
            combined.append(batch_combined)
        
        return combined


def visualize_mask(mask, seq_len: int = None):
    """
    可视化掩码矩阵
    
    Args:
        mask: 掩码张量或列表
        seq_len: 序列长度（可选）
    """
    if TORCH_AVAILABLE and hasattr(mask, 'numpy'):
        # 转换为 numpy 数组
        if len(mask.shape) == 4:
            mask_np = mask[0, 0].cpu().numpy()
        else:
            mask_np = mask.cpu().numpy()
    else:
        # 纯 Python 列表
        if len(mask) == 1 and len(mask[0]) == 1:
            mask_np = mask[0][0]
        else:
            mask_np = mask
    
    if seq_len is None:
        seq_len = len(mask_np)
    
    print(f"\n掩码可视化（序列长度: {seq_len}）:")
    print("  1 = 可见, 0 = 被掩码\n")
    print("     " + " ".join([f"{j:3d}" for j in range(seq_len)]))
    print("   +" + "-" * (seq_len * 4))
    
    for i in range(seq_len):
        row_str = " ".join([f"{int(mask_np[i][j]):3d}" for j in range(seq_len)])
        print(f"{i:3d} | {row_str}")
    
    print("\n说明:")
    print("  - 行 i 表示查询位置（当前正在预测的位置）")
    print("  - 列 j 表示键位置（可以关注的位置）")
    print("  - 对于因果掩码，只有 j <= i 的位置可见")


if __name__ == "__main__":
    print("=" * 60)
    print("掩码工具模块测试")
    print("=" * 60)
    
    seq_len = 5
    
    print(f"\n[测试 1] 生成因果掩码（序列长度: {seq_len}）")
    mask = generate_causal_mask(seq_len)
    
    if TORCH_AVAILABLE:
        print(f"掩码形状: {mask.shape}")
    else:
        print("PyTorch 不可用，使用纯 Python 实现")
    
    visualize_mask(mask, seq_len)
    
    print("\n[测试 2] 验证掩码结构")
    if TORCH_AVAILABLE:
        expected_mask = torch.tril(torch.ones(seq_len, seq_len))
        actual_mask = mask[0, 0]
        is_correct = torch.all(actual_mask == expected_mask)
        print(f"掩码是否为下三角矩阵: {'✓ 正确' if is_correct else '✗ 错误'}")
    else:
        # 纯 Python 验证
        is_correct = True
        for i in range(seq_len):
            for j in range(seq_len):
                expected = 1.0 if j <= i else 0.0
                actual = mask[0][0][i][j]
                if actual != expected:
                    is_correct = False
                    break
        print(f"掩码是否为下三角矩阵: {'✓ 正确' if is_correct else '✗ 错误'}")
    
    print("\n" + "=" * 60)
    print("掩码工具模块测试完成")
    print("=" * 60)
