#!/bin/bash
# 改进版：双视图 MMI + Energy-MLS 融合开放集。每个数据集只跑一次（seed 1，与原实验同一划分）。需要 GPU。
# 在 ~/Open_World_ECG_Classification-main 下运行：bash run_mmi_energy.sh
# 第一个参数可以只跑一个数据集：bash run_mmi_energy.sh PTB
# 环境变量 SEED（默认 1）、OUT（输出目录，默认 OpenMax_mmi）和 EXTRA（额外训练参数），例如：
#   OUT=OpenMax_mmi2 EXTRA="--scale_std 0 --wander_amp 0 --energy_w 0" bash run_mmi_energy.sh
set -e
OUT=${OUT:-OpenMax_mmi}
SEED=${SEED:-1}
mkdir -p $OUT models logs
run() {  # 数据集 batch_size 原方法同 seed 的 macro-F1（从 results_final 读，填了才会打印差值）
  [ -n "$ONLY" ] && [ "$ONLY" != "$1" ] && return
  echo "=== $1"
  ${PY:-python} run_1_train_mmi.py --dataset $1 --model resnet34 --batch_size $2 --lr 0.00005 --transform_type hardneg --seed $SEED --out_dir ./$OUT/ $EXTRA > logs/${OUT}_$1_seed${SEED}.log 2>&1
  ${PY:-python} run_2_energy_mls.py --emb $OUT/$1_seed${SEED}_emb.npz ${3:+--baseline $3}
}
ONLY=$1
run CPSC18     100 ""
run CPSC18-STE 100 ""
run PTB        300 ""
run Georgia    300 ""
OUT=$OUT SEED=$SEED ${PY:-python} - <<'PY'
import pandas as pd, glob, os
OUT, SEED = os.environ['OUT'], os.environ['SEED']
rows = []
for f in sorted(glob.glob(f'{OUT}/*_seed{SEED}_energy_mls.csv')):
    t = pd.read_csv(f); t.insert(0, 'dataset', f.split('/')[-1].replace(f'_seed{SEED}_energy_mls.csv', '')); rows.append(t)
s = pd.concat(rows); s.to_csv(f'{OUT}_seed{SEED}_summary.csv', index=False)
cols = ['dataset', 'setting', 'macro_f1', 'known_acc', 'unknown_recall', 'false_reject', 'auroc']
print(s[cols].round(4).to_string(index=False))
PY
echo "wrote ${OUT}_seed${SEED}_summary.csv"
