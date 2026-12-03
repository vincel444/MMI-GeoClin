"""--set full 时改为 56 维通用 ECG 测量（电压 + QRS 时限 + ST 偏移 + T 波幅值 + RR 节律，见 ecg_features.py），存为 ecg 层：
--feats feats.npz ecg.npz --layers layer3 ecg。
把导联电压特征（各导联 R/S 幅值、Sokolow-Lyon、Cornell、QRS 最大幅值，共 27 维）存成 volt.npz，
给 score_layers.py 当作一个额外的“层”使用：--feats feats.npz volt.npz --layers layer3 volt。
只用 fit（训练集）记录计算中位数和 IQR 做标准化，不用标签，不看测试集。
用法：python add_voltage.py --data_dir /data/openworld/PTB_szhou_all --roles run_PTB_seed1/roles.csv --fs 500 --out run_PTB_seed1/volt.npz [--workers 8]"""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from voltage_features import features, LEADS
from ecg_features import full_features, FULL_COLS
COLS = [f'R_{l}' for l in LEADS] + [f'S_{l}' for l in LEADS] + ['sokolow_lyon', 'cornell', 'qrs_amp_max']

def one(args):
    path, fs, full = args
    cols = FULL_COLS if full else COLS
    try:
        x = pd.read_csv(path).values[:, :12]                       # same reader as dataset.py
        f = full_features(x, fs) if full else features(x, fs)
        return [f.get(c, np.nan) for c in cols]
    except Exception:
        return [np.nan] * len(cols)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data_dir', required=True); ap.add_argument('--roles', required=True)
    ap.add_argument('--fs', type=float, default=500); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--out', required=True)
    ap.add_argument('--set', choices=['volt', 'full'], default='volt', help='volt: 27 维电压特征（存为 volt）；full: 56 维通用 ECG 测量（存为 ecg）')
    a = ap.parse_args()
    roles = pd.read_csv(a.roles); recs = roles['Recording'].astype(str).tolist()
    with Pool(a.workers) as p:
        X = np.array(p.map(one, [(os.path.join(a.data_dir, r), a.fs, a.set == 'full') for r in recs], chunksize=64), float)
    print('records with failed beat detection:', int(np.isnan(X).any(1).sum()))
    fit = (roles['role'] == 'fit').values
    med = np.nanmedian(X[fit], 0); iqr = np.nanpercentile(X[fit], 75, 0) - np.nanpercentile(X[fit], 25, 0)
    X = np.where(np.isnan(X), med, X); X = (X - med) / (iqr + 1e-9)
    np.savez_compressed(a.out, Recording=np.array(recs), **{('ecg' if a.set == 'full' else 'volt'): X.astype(np.float32)})
    print('wrote', a.out, X.shape)
