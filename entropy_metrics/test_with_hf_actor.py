#!/usr/bin/env python3
"""
使用已合并的 HF Actor 模型评估 AMC12 数据集（简洁版）。

用法示例：
python entropy_metrics/test_with_hf_actor.py \
  --hf-actor /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_5 \
  --base-hf-tokenizer /home/llama/test-rlif/Qwen2.5-Math-1.5B \
  --data-path /home/llama/test-rlif/datasets/amc12/data/train-00000-of-00001.parquet \
  --output-dir /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_5 \
  --max-new-tokens 2048 --temperature 0.6
"""

import os
import re
import json
import argparse
from typing import Any, Dict, List, Tuple

import torch
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def format_prompt(tokenizer: AutoTokenizer, problem: str) -> str:
    """格式化问题提示（简洁实现）"""
    prompt = (
        "Please solve the following math problem. ",
        "Think step by step and then give the final answer at the end.\n",
        "Please wrap the final answer in \\boxed{}.\n",
        f"Problem: {problem}。\n",
    )
    messages = [{"role": "user", "content": "".join(prompt)}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return text
        except Exception:
            return prompt
    return prompt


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


def load_df(data_path: str) -> pd.DataFrame:
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据集未找到: {data_path}")
    df = pd.read_parquet(data_path)
    if not set(["id", "problem", "answer"]).issubset(df.columns):
        raise ValueError("数据集缺少必要列: id/problem/answer")
    return df




def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hf-actor", type=str, required=True, help="已合并的 HF Actor 模型目录")
    p.add_argument("--base-hf-tokenizer", type=str, required=True, help="基础 HF 模型目录（用于 tokenizer）")
    p.add_argument("--data-path", type=str, required=True, help="AMC12 数据 parquet 路径")
    p.add_argument("--output-dir", type=str, required=True, help="输出目录")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.6)
    args = p.parse_args()

    ensure_dir(args.output_dir)

    # Initialize vllm
    llm = LLM(
        model=args.hf_actor,
        tokenizer=args.base_hf_tokenizer,
        trust_remote_code=True,
        tensor_parallel_size=4, #torch.cuda.device_count()
        #max_model_len=131072
    )
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_new_tokens,
    )

    df = load_df(args.data_path)

    # Prepare batch prompts
    prompts = []
    problems = []
    corrects = []
    for _, row in df.iterrows():
        problem = str(row["problem"])
        prompts.append(format_prompt(tokenizer, problem))
        problems.append(problem)
        corrects.append(row["answer"])

    # Batch generate
    outputs = llm.generate(prompts, sampling_params)

    detailed: List[Dict[str, Any]] = []
    for output, problem, correct in zip(outputs, problems, corrects):
        response = output.outputs[0].text
        extracted_answer = extract_answer(response)
        is_correct = False
        try:
            if extracted_answer != "":
                is_correct = is_math_equivalent(extracted_answer, correct)
        except Exception:
            pass
        
        detailed.append({
            "problem": problem,
            "correct_answer": correct,
            "model_response": response,
            "extracted_answer": extracted_answer,
            "is_correct": bool(is_correct),
        })

    total = len(detailed)
    correct_count = sum(1 for x in detailed if x["is_correct"]) if total > 0 else 0
    accuracy = (correct_count / total) if total > 0 else 0.0

    results_path = os.path.join(args.output_dir, "aime25_results.json")
    summary_path = os.path.join(args.output_dir, "aime25_summary.json")

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(detailed, f, ensure_ascii=False, indent=2)

    summary_obj = {
        "model_path": args.hf_actor,
        "total_questions": total,
        "correct_count": correct_count,
        "accuracy": accuracy,
        "detailed_results": detailed,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_obj, f, ensure_ascii=False, indent=2)

    print(f"写入完成：\n- {results_path}\n- {summary_path}")


if __name__ == "__main__":
    main()