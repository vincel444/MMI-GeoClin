#!/bin/bash
# MMI 大范围调参（seed 1）。每个配置 = 一组训练参数，四个数据集各训练一次，训练完自动跑 run_3 开放集评估。
# 在 ~/Open_World_ECG_Classification-main 下运行：
#   bash run_mmi_sweep.sh                         # 全部配置 × 全部数据集
#   DATASETS="PTB CPSC18-STE" bash run_mmi_sweep.sh   # 先只跑最难的两个
#   CONFIGS="w003 p1" bash run_mmi_sweep.sh           # 只跑指定配置
# 显存不够时（按顺序试，越往下越偏离原设置）：
#   EXTRA="--amp 1" bash run_mmi_sweep.sh                       # 混合精度，批大小不变
#   EXTRA="--amp 1 --mmi_sub 100" bash run_mmi_sweep.sh         # 再让第二个视图只取 100 条，SupCon 仍用整批
#   BS_PTB=150 BS_Georgia=150 EXTRA="--amp 1" bash run_mmi_sweep.sh   # 最后才减批大小（会改变 SupCon 的批内负样本数）
# 结果汇总：mmi_sweep_summary.csv（每个配置 × 数据集：原论文规则、主设置、final 行的 macro-F1 及相对原方法的差值）
set -e
BASE="--scale_std 0 --wander_amp 0 --energy_w 0"
declare -A CFG=(
  [w001]="--mmi_w 0.01"
  [w003]="--mmi_w 0.03"
  [w03]="--mmi_w 0.3"
  [w1]="--mmi_w 1.0"
  [w3]="--mmi_w 3.0"
  [t005]="--mmi_w 0.1 --mmi_temp 0.05"
  [t05]="--mmi_w 0.1 --mmi_temp 0.5"
  [t1]="--mmi_w 0.3 --mmi_temp 1.0"
  [p03]="--mmi_w 0.3 --mmi_proj 128"
  [p1]="--mmi_w 1.0 --mmi_proj 128"
  [p3]="--mmi_w 3.0 --mmi_proj 128"
  [weak]="--mmi_w 0.3 --noise_std 0.01 --shift_max 0.02"
  [strong]="--mmi_w 0.3 --noise_std 0.1 --shift_max 0.3"
  [pstrong]="--mmi_w 1.0 --mmi_proj 128 --noise_std 0.1 --shift_max 0.3")
ORDER="w001 w003 w03 w1 w3 t005 t05 t1 p03 p1 p3 weak strong pstrong"
CONFIGS=${CONFIGS:-$ORDER}
DATASETS=${DATASETS:-"CPSC18 CPSC18-STE PTB Georgia"}
declare -A BS=([CPSC18]=${BS_CPSC18:-100} [CPSC18-STE]=${BS_STE:-100} [PTB]=${BS_PTB:-300} [Georgia]=${BS_Georgia:-300})
EXTRA=${EXTRA:-}
declare -A CLIN=([CPSC18]=run_CPSC18_B_seed1 [CPSC18-STE]=run_CPSC18_S_seed1 [PTB]=run_PTB_seed1 [Georgia]=run_Georgia_1)
declare -A BASEF1=([CPSC18]=0.655 [CPSC18-STE]=0.703 [PTB]=0.607 [Georgia]=0.912)
mkdir -p logs models
for c in $CONFIGS; do
  OUT=OpenMax_sw_$c; mkdir -p $OUT
  for ds in $DATASETS; do
    [ -f $OUT/${ds}_seed1_geo_clinical.csv ] && { echo "跳过 $c $ds（已完成）"; continue; }
    echo "=== $c $ds : ${CFG[$c]} $EXTRA (batch ${BS[$ds]})"
    python run_1_train_mmi.py --dataset $ds --model resnet34 --batch_size ${BS[$ds]} --lr 0.00005 --transform_type hardneg --seed 1 \
      --out_dir ./$OUT/ $BASE ${CFG[$c]} $EXTRA > logs/${OUT}_${ds}_seed1.log 2>&1
    python run_3_geo_clinical.py --emb $OUT/${ds}_seed1_emb.npz --clinical ${CLIN[$ds]}/ecg.npz --volt ${CLIN[$ds]}/volt.npz --baseline ${BASEF1[$ds]} > /dev/null
  done
done
python - <<'PY'
import pandas as pd, glob
rows = []
for f in sorted(glob.glob('OpenMax_sw_*/*_seed1_geo_clinical.csv')):
    cfg, ds = f.split('/')[0].replace('OpenMax_sw_', ''), f.split('/')[1].replace('_seed1_geo_clinical.csv', '')
    t = pd.read_csv(f).set_index('setting')
    pick = lambda key: t.loc[[i for i in t.index if i.startswith(key)][0]]
    r = dict(config=cfg, dataset=ds)
    for name, key in (('paper', 'paper_rule'), ('main', 'z_d+geometry+clinical'), ('final', 'final')):
        r[f'{name}_f1'] = pick(key)['macro_f1']; r[f'{name}_vs'] = pick(key)['vs_original']
    rows.append(r)
s = pd.DataFrame(rows); s.to_csv('mmi_sweep_summary.csv', index=False)
pd.set_option('display.width', 200)
print(s.pivot_table(index='config', columns='dataset', values='final_vs').round(3))
print('wrote mmi_sweep_summary.csv')
PY
