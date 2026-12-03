#!/bin/bash
# Paper configurations (seeds 2, 3): nommi = original framework re-run (B, S); weak = MMI-GeoClin Stage 1 (M, F). mmi2 is an earlier, unreported variant.
# 推荐（11-23 扫描后）：CONFIGS="nommi weak" bash run_seeds23.sh   # 已跑过的 nommi 可去掉
# weak 还缺 seed 1 的 CPSC18 和 Georgia：SEEDS="1" CONFIGS="weak" bash run_seeds23.sh（会重跑 seed 1 全部 4 个数据集）
# 在 ~/Open_World_ECG_Classification-main 下运行：bash run_seeds23.sh
# 只跑一部分：SEEDS="2" CONFIGS="nommi" bash run_seeds23.sh
# 需要的临床特征目录（与原实验相同命名）：run_CPSC18_B_seed{2,3}、run_CPSC18_S_seed{2,3}、run_PTB_seed{2,3}、run_Georgia_{2,3}，
# 每个目录里要有 volt.npz 和 ecg.npz；缺 ecg.npz 时脚本会先用 add_voltage.py --set full 生成（需要该目录的 roles.csv 和数据目录 DATA）。
set -e
SEEDS=${SEEDS:-"2 3"}
CONFIGS=${CONFIGS:-"nommi weak"}
DATA=${DATA:-../data_szhou}  # set DATA=/path/to/data (folder with *_szhou_all)
declare -A EXTRA_OF=(
  [nommi]="--mmi_w 0 --noise_std 0 --shift_max 0 --scale_std 0 --wander_amp 0 --energy_w 0"
  [mmi2]="--scale_std 0 --wander_amp 0 --energy_w 0"
  [weak]="--scale_std 0 --wander_amp 0 --energy_w 0 --mmi_w 0.3 --noise_std 0.01 --shift_max 0.02")
clin_dir() {  # 数据集 seed -> 临床特征目录
  case $1 in CPSC18) echo run_CPSC18_B_seed$2;; CPSC18-STE) echo run_CPSC18_S_seed$2;; PTB) echo run_PTB_seed$2;; Georgia) echo run_Georgia_$2;; esac; }
data_dir() { case $1 in CPSC18|CPSC18-STE) echo $DATA/CPSC18_szhou_all;; *) echo $DATA/$1_szhou_all;; esac; }
fs_of() { echo 500; }  # 原代码所有数据集都按 500 Hz 读取
for SEED in $SEEDS; do
  for ds in CPSC18 CPSC18-STE PTB Georgia; do
    c=$(clin_dir $ds $SEED)
    [ -f $c/volt.npz ] || { echo "缺少 $c/volt.npz，先生成后再运行"; exit 1; }
    [ -f $c/ecg.npz ] || python add_voltage.py --set full --data_dir $(data_dir $ds) --roles $c/roles.csv --fs $(fs_of $ds) --out $c/ecg.npz --workers 8
  done
  for cfg in $CONFIGS; do
    OUT=OpenMax_$cfg SEED=$SEED EXTRA="${EXTRA_OF[$cfg]} --data_path ${DATA%/}/" bash run_mmi_energy.sh
    for ds in CPSC18 CPSC18-STE PTB Georgia; do
      c=$(clin_dir $ds $SEED)
      python run_3_geo_clinical.py --emb OpenMax_$cfg/${ds}_seed${SEED}_emb.npz --clinical $c/ecg.npz --volt $c/volt.npz
    done
  done
done
echo "完成。上传 OpenMax_{nommi,weak}/*_seed*_geo_clinical.csv，以及原方法 seed 2、3 的 macro-F1（results_final 里）。"
