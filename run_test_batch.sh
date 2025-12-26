python /home/llama/test-rlif/entropy_metrics/pass@k.py \
    --data_path /home/llama/test-rlif/datasets/aime24/train-00000-of-00001.parquet \
    --model_path /home/llama/test-rlif/Qwen2.5-Math-1.5B \
    --tokenizer_path /home/llama/test-rlif/Qwen2.5-Math-1.5B \
    --output_dir /home/llama/test-rlif/test_res_qwen/origin \
    --max_tokens 4096
echo "origin完成"

python /home/llama/test-rlif/entropy_metrics/pass@k.py \
    --data_path /home/llama/test-rlif/datasets/aime24/train-00000-of-00001.parquet \
    --model_path /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_5 \
    --tokenizer_path /home/llama/test-rlif/Qwen2.5-Math-1.5B \
    --output_dir /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_5 \
    --max_tokens 4096
echo "1完成"

python /home/llama/test-rlif/entropy_metrics/pass@k.py \
    --data_path /home/llama/test-rlif/datasets/aime24/train-00000-of-00001.parquet \
    --model_path /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_4 \
    --tokenizer_path /home/llama/test-rlif/Qwen2.5-Math-1.5B \
    --output_dir /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_4 \
    --max_tokens 4096
echo "2完成"

python /home/llama/test-rlif/entropy_metrics/pass@k.py \
    --data_path /home/llama/test-rlif/datasets/aime24/train-00000-of-00001.parquet \
    --model_path /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_3 \
    --tokenizer_path /home/llama/test-rlif/Qwen2.5-Math-1.5B \
    --output_dir /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_3 \
    --max_tokens 4096
echo "3完成"

python /home/llama/test-rlif/entropy_metrics/pass@k.py \
    --data_path /home/llama/test-rlif/datasets/aime24/train-00000-of-00001.parquet \
    --model_path /home/llama/test-rlif/checkpoints/TTRL/0826-152919/global_step_240/actor_hf_model \
    --tokenizer_path /home/llama/test-rlif/Qwen2.5-Math-1.5B \
    --output_dir /home/llama/test-rlif/test_res_qwen/TTRL \
    --max_tokens 4096
echo "ttrl完成"

# python entropy_metrics/test_with_hf_actor.py \
#   --hf-actor /home/llama/test-rlif/Qwen2.5-Math-1.5B \
#   --base-hf-tokenizer /home/llama/test-rlif/Qwen2.5-Math-1.5B \
#   --data-path /home/llama/test-rlif/datasets/aime25/aime25.parquet \
#   --output_dir /home/llama/test-rlif/test_res_qwen/origin \
#   --max-new-tokens 4096 --temperature 0.6
# echo "origin完成"

# python entropy_metrics/test_with_hf_actor.py \
#   --hf-actor /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_5 \
#   --base-hf-tokenizer /home/llama/test-rlif/Qwen2.5-Math-1.5B \
#   --data-path /home/llama/test-rlif/datasets/aime25/aime25.parquet \
#   --output_dir /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_5 \
#   --max-new-tokens 10240 --temperature 0.6
# echo "第一个完成"

# python entropy_metrics/test_with_hf_actor.py \
#   --hf-actor /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_4 \
#   --base-hf-tokenizer /home/llama/test-rlif/Qwen2.5-Math-1.5B \
#   --data-path /home/llama/test-rlif/datasets/aime25/aime25.parquet \
#   --output_dir /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_4 \
#   --max-new-tokens 24096 --temperature 0.6
# echo "第二个完成"

# python entropy_metrics/test_with_hf_actor.py \
#   --hf-actor /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_3 \
#   --base-hf-tokenizer /home/llama/test-rlif/Qwen2.5-Math-1.5B \
#   --data-path /home/llama/test-rlif/datasets/aime25/aime25.parquet \
#   --output_dir /home/llama/test-rlif/test_res_qwen/MYRLIF/merged_hf_actor_3 \
#   --max-new-tokens 24096 --temperature 0.6
# echo "第三个完成"

# python entropy_metrics/test_with_hf_actor.py \
#   --hf-actor /home/llama/test-rlif/checkpoints/TTRL/0826-152919/global_step_240/actor_hf_model \
#   --base-hf-tokenizer /home/llama/test-rlif/checkpoints/TTRL/0826-152919/global_step_240/actor_hf_model \
#   --data-path /home/llama/test-rlif/datasets/aime25/aime25.parquet \
#   --output_dir /home/llama/test-rlif/test_res_qwen/TTRL \
#   --max-new-tokens 24096 --temperature 0.6
# echo "ttrl完成"