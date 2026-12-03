"""RQ7 / 引言预实验：导出每条记录的原型几何量，并计算 AUROC（只用 CPU，几秒）。

对一个 emb.npz：
- 输出 <同名>_geometry.csv.gz：每条记录的 split、组别（known / unknown / hardneg）、d1、d2、d1/d2、到所有原型的平均距离、e_loc。
  Claude 用它画"真实未知 vs 困难负样本"的分布图，不需要上传大的 emb.npz。
- 打印并保存 <同名>_geometry_auroc.csv：
    test 未知 vs test 已知、valid 困难负样本 vs valid 已知，
    分别用 平均距离、d1/d2、d1、(d2/ρ)²−(d1/ρ)² 的中位数（ρ = train 类内距离中位数）。
  这是引言里 "0.14–0.43 vs 0.93–0.96" 和 "10³–10⁴" 在原框架（nommi）嵌入上的重算。

用法：python run_5_geometry.py --emb OpenMax_nommi/PTB_seed2_emb.npz
"""
import argparse
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from run_2_energy_mls import Scorer


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--emb', required=True); a = ap.parse_args()
    z = np.load(a.emb, allow_pickle=False); S, unseen = int(z['seen']), int(z['unseen'])
    Z, split, lab, org = z['emb'].astype(np.float64), z['split'].astype(str), z['label'], z['org_label']
    tr_known = (split == 'train') & (lab < S)
    sc = Scorer(Z[tr_known], lab[tr_known], S)
    D = np.linalg.norm(Z[:, None, :] - sc.mu[None], axis=2); pred = D.argmin(1); Ds = np.sort(D, 1)
    group = np.where(lab >= S, 'hardneg', 'known'); group = np.where((split == 'test') & (org == unseen), 'unknown', group)
    df = pd.DataFrame(dict(Recording=z['Recording'].astype(str), split=split, group=group, label=lab, org_label=org,
                           d1=Ds[:, 0], d2=Ds[:, 1], ratio=Ds[:, 0] / Ds[:, 1], mean_dist=D.mean(1),
                           e_loc=(Ds[:, 0] - sc.m[pred]) / sc.s[pred]))
    out = a.emb.replace('_emb.npz', '_geometry.csv.gz'); df.to_csv(out, index=False)
    rows = []
    for name, pos, neg in (('test unknown vs test known', (split == 'test') & (group == 'unknown'), (split == 'test') & (group == 'known')),
                           ('valid hardneg vs valid known', (split == 'valid') & (group == 'hardneg'), (split == 'valid') & (group == 'known'))):
        if pos.sum() == 0 or neg.sum() == 0: continue
        y = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
        r = dict(comparison=name, n_pos=int(pos.sum()), n_neg=int(neg.sum()))
        for col in ('mean_dist', 'ratio', 'd1'):
            r[f'auroc_{col}'] = roc_auc_score(y, np.r_[df[col].values[pos], df[col].values[neg]])
        rows.append(r)
    gap = (Ds[:, 1] / sc.rho) ** 2 - (Ds[:, 0] / sc.rho) ** 2
    rows.append(dict(comparison='median squared normalised gap (all real records)', n_pos=int((group != 'hardneg').sum()),
                     auroc_mean_dist=float(np.median(gap[group != 'hardneg']))))
    res = pd.DataFrame(rows); res.to_csv(a.emb.replace('_emb.npz', '_geometry_auroc.csv'), index=False)
    print(res.round(4).to_string(index=False)); print('wrote', out)


if __name__ == '__main__':
    main()
