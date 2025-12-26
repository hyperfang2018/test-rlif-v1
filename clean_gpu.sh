#!/bin/bash

# 显存清理脚本
# 用于强制结束 vLLM 进程并释放显存

echo "正在清理 vLLM 相关进程..."

# 1. 强制结束包含 'vllm' 的进程
pkill -9 -f vllm

# 2. 结束 Python 的 multiprocessing resource_tracker (常随 vLLM 残留)
pkill -9 -f resource_tracker

# 3. (可选) 结束所有 Python 进程 - 如果上面的不够彻底，取消下面注释
# pkill -9 -f python

echo "清理完成。当前 GPU 状态："
nvidia-smi