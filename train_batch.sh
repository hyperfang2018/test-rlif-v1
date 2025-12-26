source ~/miniconda3/etc/profile.d/conda.sh

conda deactivate

conda activate empo
echo "当前激活的环境: $(conda info )"
source ./set_path.sh

cd  ./MyRLIF/verl

bash examples/ttrl/Qwen-2.5-Math/amc.sh

echo "完成1"

bash examples/ttrl/Qwen-2.5-Math/math.sh

echo "完成2"

bash examples/ttrl/Qwen-2.5-Math-7B/amc.sh

echo "完成3"

bash examples/ttrl/Qwen-2.5-Math-7B/aime.sh

echo "完成4"

bash examples/ttrl/Qwen-2.5-Math-7B/math.sh

