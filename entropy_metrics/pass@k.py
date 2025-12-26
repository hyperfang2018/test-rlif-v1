import os
import re
import json
import argparse
from typing import Any, Dict, List, Tuple
import json
import pandas as pd
import numpy as np
from scipy.special import comb
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# ==========================================
# 1. 核心数学公式：Pass@k 无偏估计
# ==========================================
def estimate_pass_at_k(n, c, k):
    """
    计算 pass@k 的无偏估计。
    n: 采样总数 (samples per problem)
    c: 通过测试的数量 (correct samples)
    k: k 值
    公式: 1 - C(n-c, k) / C(n, k)
    """
    if n < k:
        return 0.0
    if c == n:
        return 1.0
    
    # 核心计算 (使用 scipy.special.comb 保证数值稳定)
    prob_all_wrong = comb(n - c, k) / comb(n, k)
    return 1.0 - prob_all_wrong

# ==========================================
# 2. 答案验证函数 (请替换为你的逻辑)
# ==========================================
def format_prompt(tokenizer, problem: str) -> str:
    """格式化问题提示（简洁实现）"""
    # prompt = (
    #     "Please solve the following math problem. ",
    #     "Think step by step and then give the final answer at the end.\n",
    #     "Please wrap the final answer in \\boxed{}.\n",
    #     f"Problem: {problem}。\n",
    # )
    # prompt_str = "".join(prompt)

    # prompt_str = problem

    prompt = (
        f"{problem} \n\n",
        "Please reason step by step, and put your final answer within \\boxed{}",
    )
    prompt_str = "".join(prompt)

    messages = [{"role": "user", "content": prompt_str}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return text
        except Exception:
            return prompt_str
    return prompt_str

def clean_latex(text: str) -> str:
    """
    标准化 LaTeX 字符串，用于后续比对。
    参考自 Hendrycks MATH 官方评测脚本。
    """
    if not text:
        return ""
        
    # 1. 移除 \boxed{} 包装
    # 注意：这里假设输入已经是提取出的答案，或者只包含一个 \boxed
    # 如果是完整输出，需要先用 extract_answer 处理
    text = str(text).strip()
    
    # 移除 \left 和 \right
    text = text.replace('\\left', '').replace('\\right', '')
    
    # 标准化分数格式：\dfrac -> \frac
    text = text.replace('\\dfrac', '\\frac')
    text = text.replace('\\tfrac', '\\frac')
    
    # 移除 displaystyle, limits 等修饰符
    text = text.replace('\\displaystyle', '')
    text = text.replace('\\limits', '')
    
    # 处理单位和货币符号（视情况而定，MATH数据集通常需要处理）
    text = text.replace('\\$', '') 
    
    # 移除所有空白字符（空格、换行等），这是关键，因为 LaTeX 对空格不敏感
    text = "".join(text.split())
    
    return text

def is_math_equivalent(ans: str, ground_truth: str) -> bool:
    """
    判断模型输出与标准答案是否一致。
    """

    pred_norm = clean_latex(ans)
    gold_norm = clean_latex(ground_truth)
    
    # 3. 比对
    if pred_norm == gold_norm:
        return True
        
    # 4. 进阶比对（可选）：如果字符串不匹配，尝试数值比对
    # 例如 0.5 和 1/2
    try:
        # 注意：eval 有安全风险，仅在可信环境下使用
        if eval(pred_norm) == eval(gold_norm):
            return True
        # 更好的方式是使用 sympy.simplify(pred) == sympy.simplify(gold)
        # 但 sympy 解析 LaTeX 比较慢且容易报错，这里仅作演示
    except:
        pass
        
    return False

def extract_answer(text: str) -> str:
    """
    从模型响应中提取答案，支持嵌套括号，并提取最后一个 \\boxed{}。
    """
    if not text:
        return ""
    
    # 查找所有 \\boxed{ 的起始位置
    boxed_indices = [m.start() for m in re.finditer(r"\\boxed\{", text)]
    if not boxed_indices:
        return ""

    # 从最后一个 \\boxed{ 开始尝试提取
    # 这样可以处理 Chain of Thought 中间可能出现的 boxed，通常最后一个才是最终答案
    for start_pos in reversed(boxed_indices):
        content_start = start_pos + len("\\boxed{")
        balance = 1
        for i in range(content_start, len(text)):
            char = text[i]
            if char == '{':
                balance += 1
            elif char == '}':
                balance -= 1
            
            if balance == 0:
                return text[content_start:i].strip()
    
    return ""
# ==========================================
# 2.5 Bootstrap 统计分析与 Summary
# ==========================================
def perform_bootstrap_analysis(df, k_list, n_bootstrap=1000, confidence_level=0.95):
    """
    对 Pass@k 进行 Bootstrap 重采样分析，计算均值、方差和置信区间。
    """
    results = {}
    n_total = len(df)
    
    if n_total == 0:
        return results

    print(f"Running Bootstrap Analysis (n_boot={n_bootstrap}, confidence={confidence_level})...")
    
    for k in k_list:
        col = f"pass@{k}"
        if col not in df.columns:
            continue
            
        # 原始数据: 每个问题在该 k 下的 pass@k 分数
        data = df[col].values
        
        # Bootstrap 重采样: 向量化实现
        # 生成随机索引: shape (n_bootstrap, n_total)
        indices = np.random.randint(0, n_total, size=(n_bootstrap, n_total))
        resampled_data = data[indices] # shape (n_bootstrap, n_total)
        resampled_means = resampled_data.mean(axis=1) # shape (n_bootstrap,)
        
        # 计算统计量
        mean_est = np.mean(resampled_means)
        std_est = np.std(resampled_means)
        
        alpha = (1 - confidence_level) / 2
        ci_lower = np.percentile(resampled_means, alpha * 100)
        ci_upper = np.percentile(resampled_means, (1 - alpha) * 100)
        
        results[col] = {
            "mean": float(mean_est),
            "std": float(std_est),
            "ci_lower": float(ci_lower),
            "ci_upper": float(ci_upper),
            "confidence_level": confidence_level
        }
        
    return results

def print_summary_table(stats):
    """
    打印格式化的汇总表格
    """
    print("\n" + "="*90)
    print(f"{'Metric':<10} | {'Mean':<10} | {'Std Dev':<10} | {'95% CI':<30} | {'% Score':<10}")
    print("-" * 90)
    
    for k, v in stats.items():
        mean_val = v['mean']
        std_val = v['std']
        ci_str = f"[{v['ci_lower']:.4f}, {v['ci_upper']:.4f}]"
        pct_str = f"{mean_val*100:.2f}%"
        
        print(f"{k:<10} | {mean_val:.4f}     | {std_val:.4f}     | {ci_str:<30} | {pct_str:<10}")
    print("="*90 + "\n")

# ==========================================
# 3. 主评测流程
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="AIME Pass@k Evaluation using vLLM")
    
    # 路径配置
    parser.add_argument("--data_path", type=str, required=True, help="Parquet 数据路径")
    parser.add_argument("--model_path", type=str, required=True, help="模型权重路径")
    parser.add_argument("--tokenizer_path", type=str, required=True, help="Tokenizer 路径")
    parser.add_argument("--output_dir", type=str, default="./vllm_results", help="结果输出目录")
    
    # 采样配置
    parser.add_argument("--n_samples", type=int, default=256, help="每道题生成的样本数 n (建议 >= 32)")
    parser.add_argument("--temperature", type=float, default=0.6, help="温度")
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-P")
    parser.add_argument("--max_tokens", type=int, default=10240, help="最大生成长度")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90, help="显存占用比例")

    args = parser.parse_args()

    # 1. 检查 k 值要求
    # 我们要测 [1, 5, 10, 16]，所以 n 必须 >= 16
    target_ks = [1, 5, 10, 16]
    assert args.n_samples >= max(target_ks), f"n_samples ({args.n_samples}) 必须大于等于最大的 k ({max(target_ks)})"

    os.makedirs(args.output_dir, exist_ok=True)

    # ---------------------------------------------------
    # 2. 加载数据
    # ---------------------------------------------------
    print(f"Loading data from {args.data_path}...")
    df = pd.read_parquet(args.data_path)
    problems = df.to_dict('records')
    print(f"Total problems: {len(problems)}")

    # ---------------------------------------------------
    # 3. 初始化 vLLM
    # ---------------------------------------------------
    print(f"Initializing vLLM with model: {args.model_path}")
    print(f"Tokenizer: {args.tokenizer_path}")
    
    # 加载 Tokenizer 用于 Prompt 格式化
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    
    # vLLM 可以直接指定 tokenizer 路径
    llm = LLM(
        model=args.model_path,
        tokenizer=args.tokenizer_path,
        trust_remote_code=True,
        dtype="auto",
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=False, # # 设为 True 有时可以解决 CUDA Graph 问题，但在 
        tensor_parallel_size=4, 
        #max_model_len=131072
    )

    # 配置采样参数
    # vLLM 的强大之处：直接在 SamplingParams 里设置 n，它会高效地并发生成
    sampling_params = SamplingParams(
        n=args.n_samples,            # 一次生成 n 个样本
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        stop=None                    # 如果有停止符（如 "Question:"）在这里添加 list
    )

    # ---------------------------------------------------
    # 4. 批量推理
    # ---------------------------------------------------
    print(f"Starting generation for {len(problems)} problems (n={args.n_samples})...")
    
    prompts = []
    for p in problems:
        q_text = p.get('problem', '')
        # 使用 format_prompt
        full_prompt = format_prompt(tokenizer, q_text)
        prompts.append(full_prompt)

    outputs = llm.generate(prompts, sampling_params)

    # ---------------------------------------------------
    # 5. 处理结果与计算 Pass@k
    # ---------------------------------------------------
    print("Processing results...")
    
    all_details = []  # 详细记录
    summary_stats = [] # 汇总记录

    # 遍历每道题的输出
    for i, request_output in enumerate(outputs):
        problem_data = problems[i]
        prompt_used = request_output.prompt
        
        # request_output.outputs 包含 n 个 CompletionOutput
        generated_candidates = request_output.outputs
        
        correct_count = 0
        
        # 遍历这道题生成的 n 个答案
        for j, completion in enumerate(generated_candidates):
            gen_text = completion.text
            gen_answer = extract_answer(gen_text)
            # 验证
            is_correct = is_math_equivalent(gen_answer, problem_data.get('answer', ''))
            if is_correct:
                correct_count += 1
            
            # 存入详细日志
            all_details.append({
                "problem_id": i,
                # "prompt": prompt_used,
                "sample_id": j,
                "generated_text": gen_text,
                "is_correct": is_correct,
                "ground_truth": problem_data.get('answer', ''),
                "answer":gen_answer,
            })

        # 计算这道题的 Pass@k
        stats = {
            "problem_id": i,
            "total_samples": args.n_samples,
            "correct_samples": correct_count
        }
        
        for k in target_ks:
            stats[f"pass@{k}"] = estimate_pass_at_k(args.n_samples, correct_count, k)
        
        summary_stats.append(stats)

    # ---------------------------------------------------
    # 6. 保存输出
    # ---------------------------------------------------
    # 保存详细 csv
    df_details = pd.DataFrame(all_details)
    details_path = os.path.join(args.output_dir, "aime24_@k_wPrompt_details.csv")
    df_details.to_csv(details_path, index=False)
    print(f"Details saved to {details_path}")

    # 保存汇总 csv
    df_summary = pd.DataFrame(summary_stats)
    summary_path = os.path.join(args.output_dir, "aime24_@k_wPrompt_summary.csv")
    df_summary.to_csv(summary_path, index=False)
    print(f"Summary saved to {summary_path}")

    # ---------------------------------------------------
    # 7. 打印最终指标与 Bootstrap 分析
    # ---------------------------------------------------
    print("\n" + "="*40)
    print(f"FINAL METRICS (n={args.n_samples})")
    print("="*40)
    
    final_metrics = {}
    
    # 1. 执行 Bootstrap 分析
    bootstrap_stats = perform_bootstrap_analysis(df_summary, target_ks)
    
    # 2. 打印 Summary 表格
    print_summary_table(bootstrap_stats)
    
    # 3. 准备 JSON 输出
    for k in target_ks:
        # 兼容旧格式，直接存 mean
        col_name = f"pass@{k}"
        if col_name in bootstrap_stats:
            final_metrics[col_name] = bootstrap_stats[col_name]['mean']
        else:
            final_metrics[col_name] = df_summary[col_name].mean() if col_name in df_summary else 0.0

    final_metrics["bootstrap_details"] = bootstrap_stats
    
    with open(os.path.join(args.output_dir, "aime24_@k_wPrompt_metrics.json"), "w") as f:
        json.dump(final_metrics, f, indent=4)
    print(f"Metrics saved to {os.path.join(args.output_dir, 'aime24_@k_wPrompt_metrics.json')}")

if __name__ == "__main__":
    main()