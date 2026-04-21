"""
GPT 类 Decoder-Only 模型因果掩码实现
主入口文件 - 处理依赖检查和环境兼容

使用方法:
    python run.py              # 运行所有测试
    python run.py --demo       # 运行演示模式（原理说明）
    python run.py --test       # 运行测试套件
"""

import sys
import warnings

# 尝试导入 PyTorch
TORCH_AVAILABLE = False
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    warnings.warn(
        "PyTorch 未安装。将使用简化版实现（原理演示模式）。"
    )


def check_environment():
    """
    检查运行环境
    """
    print("=" * 60)
    print("GPT 类 Decoder-Only 模型因果掩码实现")
    print("=" * 60)
    
    print("\n[环境检查]")
    print(f"  Python 版本: {sys.version.split()[0]}")
    
    if TORCH_AVAILABLE:
        print(f"  PyTorch 版本: {torch.__version__}")
        print(f"  CUDA 可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA 设备: {torch.cuda.get_device_name(0)}")
        print("\n  ✓ PyTorch 已安装，将运行完整实现")
    else:
        print("  ✗ PyTorch 未安装")
        print("\n  [提示] 如要运行完整实现，请安装 PyTorch:")
        print("    pip install torch")
        print("\n  将使用简化版实现（原理演示模式）")
    
    return TORCH_AVAILABLE


def run_demo():
    """
    运行演示模式
    """
    print("\n" + "=" * 60)
    print("演示模式")
    print("=" * 60)
    
    print("""
演示内容：
  1. 因果掩码生成和可视化
  2. 因果注意力机制原理
  3. Decoder-Only 模型架构
  4. 自回归生成过程
  5. 采样策略说明
""")
    
    # 1. 因果掩码演示
    print("\n" + "-" * 60)
    print("1. 因果掩码生成和可视化")
    print("-" * 60)
    
    from mask_utils import generate_causal_mask, visualize_mask
    
    seq_len = 5
    mask = generate_causal_mask(seq_len)
    
    print(f"\n序列长度: {seq_len}")
    visualize_mask(mask, seq_len)
    
    print("""
因果掩码说明：
  - 行 i 表示当前正在预测的位置（查询位置）
  - 列 j 表示可以关注的位置（键位置）
  - 1 表示可见，0 表示被掩码（不可见）
  - 对于因果掩码，只有 j <= i 的位置可见
""")
    
    # 2. 因果注意力演示
    print("\n" + "-" * 60)
    print("2. 因果注意力机制原理")
    print("-" * 60)
    
    from causal_attention import visualize_attention_pattern
    visualize_attention_pattern(seq_len=5, num_heads=4)
    
    # 3. 模型架构演示
    print("\n" + "-" * 60)
    print("3. Decoder-Only 模型架构")
    print("-" * 60)
    
    from decoder import visualize_decoder_architecture
    visualize_decoder_architecture(num_layers=2)
    
    # 4. 自回归生成演示
    print("\n" + "-" * 60)
    print("4. 自回归生成过程")
    print("-" * 60)
    
    from generation import visualize_generation_process
    visualize_generation_process(seq_len=4, max_new_tokens=3)
    
    # 5. 采样策略说明
    print("\n" + "-" * 60)
    print("5. 采样策略说明")
    print("-" * 60)
    
    from generation import explain_sampling_strategies
    explain_sampling_strategies()
    
    print("\n" + "=" * 60)
    print("演示完成！")
    print("=" * 60)


def run_test_suite():
    """
    运行测试套件
    """
    from test_causal_mask import run_all_tests
    return run_all_tests()


def show_help():
    """
    显示帮助信息
    """
    print("""
用法: python run.py [选项]

选项:
  --demo, -d    运行演示模式（原理说明）
  --test, -t    运行测试套件
  --help, -h    显示此帮助信息

示例:
  python run.py              # 自动检测环境并运行
  python run.py --demo       # 运行演示模式
  python run.py --test       # 运行测试套件

模块说明:
  mask_utils.py      - 掩码工具函数
  causal_attention.py - 因果注意力机制
  decoder.py         - Decoder 层和模型
  generation.py      - 文本生成函数
  test_causal_mask.py - 测试脚本
  run.py             - 主入口文件
""")


def main():
    """
    主函数
    """
    # 检查命令行参数
    args = sys.argv[1:]
    
    # 显示帮助
    if "--help" in args or "-h" in args:
        show_help()
        return
    
    # 检查环境
    has_torch = check_environment()
    
    # 确定运行模式
    run_demo_mode = "--demo" in args or "-d" in args or not has_torch
    run_test_mode = "--test" in args or "-t" in args
    
    # 如果没有指定模式，根据环境自动选择
    if not run_demo_mode and not run_test_mode:
        if has_torch:
            run_test_mode = True
        else:
            run_demo_mode = True
    
    # 运行相应模式
    if run_demo_mode:
        run_demo()
    
    if run_test_mode:
        success = run_test_suite()
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
