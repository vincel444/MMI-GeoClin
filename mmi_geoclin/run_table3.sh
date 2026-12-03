#!/bin/bash
# 表 3 第二、三组（融合权重、k、α）+ 表 2 的 OpenMax 行。只用 CPU，在 ~/Open_World_ECG_Classification-main 下运行：
#   PY=<openecg 的 python> bash run_table3.sh
set -e
PY=${PY:-python}
clin_dir() { case $1 in CPSC18) echo run_CPSC18_B_seed$2;; CPSC18-STE) echo run_CPSC18_S_seed$2;; PTB) echo run_PTB_seed$2;; Georgia) echo run_Georgia_$2;; esac; }
for s in ${SEEDS:-2 3}; do for ds in CPSC18 CPSC18-STE PTB Georgia; do
  c=$(clin_dir $ds $s)
  $PY run_6_sensitivity_openmax.py --emb OpenMax_weak/${ds}_seed${s}_emb.npz --volt $c/volt.npz --only sens
  $PY run_6_sensitivity_openmax.py --emb OpenMax_nommi/${ds}_seed${s}_emb.npz --volt $c/volt.npz --only openmax
  $PY run_6_sensitivity_openmax.py --emb OpenMax_weak/${ds}_seed${s}_emb.npz --volt $c/volt.npz --only openmax
done; done
tar czf table3_openmax_results.tar.gz $(ls OpenMax_{nommi,weak}/*_seed*_sensitivity.csv OpenMax_{nommi,weak}/*_seed*_openmax.csv 2>/dev/null)
echo "wrote table3_openmax_results.tar.gz"
