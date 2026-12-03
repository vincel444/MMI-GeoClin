#!/bin/bash
# 锁定版 MMI-GeoClin 剩余实验（2026-11-28）。在 ~/Open_World_ECG_Classification-main 下运行。
# 方法已锁定：Stage 1 = weak（λ=0.3，σ=0.01，δ=0.02 s，τ=0.2，无投影头）；Stage 2 = e_loc : e_geo : 电压 kNN = 17:5:15，k=2，α=0.09。
# 对照：nommi（原框架重跑，去掉 InfoNCE）。
#
# 用法：
#   PY=~/miniconda3/envs/openecg/bin/python DATA=/data/openworld bash run_remaining.sh            # 跑 A–D、F（不训练）
#   STEPS="A C D F" bash run_remaining.sh                                                        # 只跑 CPU 部分
#   STEPS="E" SEED4=4 bash run_remaining.sh                                                      # 可选：训练并评估 seed 4（需要 GPU）
#
# A  run_3 重跑（带 abl_L/G/C/S 消融行）+ Georgia 去重（--dedup 1）      CPU，几分钟
# B  run_4 噪声鲁棒性 + 推理耗时                                          GPU（CPU 也可，慢）
# C  run_5 原型几何量（引言证据在 nommi 嵌入上重算）                       CPU，几秒
# D  从训练日志收集训练耗时                                               几秒
# E  可选：seed 4 训练（nommi、weak）+ roles + 电压特征 + run_3 + run_4     GPU
# F  打包结果到 remaining_results.tar.gz
set -e
PY=${PY:-python}
DATA=${DATA:-/data/openworld}; DATA=${DATA%/}
SEEDS=${SEEDS:-"2 3"}
CONFIGS=${CONFIGS:-"nommi weak"}
STEPS=${STEPS:-"A B C D F"}
SEED4=${SEED4:-4}
DSETS="CPSC18 CPSC18-STE PTB Georgia"
declare -A EXTRA_OF=(
  [nommi]="--mmi_w 0 --noise_std 0 --shift_max 0 --scale_std 0 --wander_amp 0 --energy_w 0"
  [weak]="--scale_std 0 --wander_amp 0 --energy_w 0 --mmi_w 0.3 --noise_std 0.01 --shift_max 0.02")
clin_dir() { case $1 in CPSC18) echo run_CPSC18_B_seed$2;; CPSC18-STE) echo run_CPSC18_S_seed$2;; PTB) echo run_PTB_seed$2;; Georgia) echo run_Georgia_$2;; esac; }
data_dir() { case $1 in CPSC18|CPSC18-STE) echo $DATA/CPSC18_szhou_all;; *) echo $DATA/$1_szhou_all;; esac; }
has() { [[ " $STEPS " == *" $1 "* ]]; }
mkdir -p logs

step_A() {  # $1 = seed
  for cfg in $CONFIGS; do for ds in $DSETS; do
    c=$(clin_dir $ds $1); e=OpenMax_$cfg/${ds}_seed$1_emb.npz
    [ -f $e ] || { echo "跳过 $e（不存在）"; continue; }
    $PY run_3_geo_clinical.py --emb $e --clinical $c/ecg.npz --volt $c/volt.npz
    if [ $ds = Georgia ]; then $PY run_3_geo_clinical.py --emb $e --clinical $c/ecg.npz --volt $c/volt.npz --dedup 1; fi
  done; done
}
step_B() {
  for cfg in $CONFIGS; do for ds in $DSETS; do
    if [ ! -f OpenMax_$cfg/${ds}_seed$1_emb.npz ]; then continue; fi
    echo "=== run_4 $cfg $ds seed$1"
    $PY run_4_noise.py --dataset $ds --out_dir OpenMax_$cfg --seed $1 --data_path $DATA/ 2>&1 | tee logs/noise_${cfg}_${ds}_seed$1.log
  done; done
}
step_C() {
  for cfg in $CONFIGS; do for ds in $DSETS; do
    e=OpenMax_$cfg/${ds}_seed$1_emb.npz; if [ -f $e ]; then $PY run_5_geometry.py --emb $e; fi
  done; done
}

if has E; then
  for cfg in $CONFIGS; do
    OUT=OpenMax_$cfg SEED=$SEED4 EXTRA="${EXTRA_OF[$cfg]} --data_path $DATA/" PY=$PY bash run_mmi_energy.sh
  done
  for ds in $DSETS; do
    c=$(clin_dir $ds $SEED4)
    $PY make_roles.py --emb OpenMax_nommi/${ds}_seed${SEED4}_emb.npz --check OpenMax_weak/${ds}_seed${SEED4}_emb.npz --out $c/roles.csv
    [ -f $c/volt.npz ] || $PY add_voltage.py --set volt --data_dir $(data_dir $ds) --roles $c/roles.csv --fs 500 --out $c/volt.npz --workers 8
    [ -f $c/ecg.npz ]  || $PY add_voltage.py --set full --data_dir $(data_dir $ds) --roles $c/roles.csv --fs 500 --out $c/ecg.npz --workers 8
  done
  step_A $SEED4; step_B $SEED4; step_C $SEED4
fi
for s in $SEEDS; do
  if has A; then step_A $s; fi
  if has B; then step_B $s; fi
  if has C; then step_C $s; fi
done
if has D; then
  echo "config,dataset,seed,train_seconds" > train_time.csv
  for f in logs/OpenMax_*_seed*.log; do
    if [ ! -f "$f" ]; then continue; fi
    b=$(basename $f .log); b=${b#OpenMax_}; cfg=${b%%_*}; rest=${b#*_}; ds=${rest%_seed*}; sd=${rest##*_seed}
    t=$(grep -o 'done in [0-9]*s' $f | tail -1 | grep -o '[0-9]*' || true)
    if [ -n "$t" ]; then echo "$cfg,$ds,$sd,$t" >> train_time.csv; fi
  done
  cat train_time.csv
fi
if has F; then
  tar czf remaining_results.tar.gz \
    $(ls train_time.csv OpenMax_{nommi,weak}/*_seed*_geo_clinical*.csv OpenMax_{nommi,weak}/*_seed*_noise.csv \
         OpenMax_{nommi,weak}/*_seed*_geometry.csv.gz OpenMax_{nommi,weak}/*_seed*_geometry_auroc.csv \
         OpenMax_{nommi,weak}/*_seed*_energy_mls.csv OpenMax_{nommi,weak}/*_seed*_params.json \
         OpenMax_{nommi,weak}_seed*_summary.csv logs/noise_*.log 2>/dev/null)
  echo "wrote remaining_results.tar.gz；另请附上原方法 seed 2、3（以及 4，如跑了）在 results_final 里的 macro-F1。"
fi
