"""表 3（RQ2 第二、三组）参数敏感性 + 表 2 的 OpenMax 列（只用 CPU，几分钟）。

对一个 emb.npz（seed 2、3 的 weak = 完整方法）和对应的 volt.npz：
1. 敏感性：在锁定值 (17,5,15)、k=2、α=0.09 周围一次只改一个参数：
     w_loc ∈ {0, 8.5, 17, 34}，w_geo ∈ {0, 2.5, 5, 10}，w_clin ∈ {0, 7.5, 15, 30}，
     k ∈ {1, 2, 3, 5, 10}，α ∈ {0.05, 0.07, 0.09, 0.11, 0.15}
   输出 <同名>_sensitivity.csv。
2. OpenMax（按原型距离做 EVT 的适配版）：嵌入空间里每类的激活向量均值取原型 p_j；
   每类用训练集中被正确分到该类的记录到 p_j 的距离，取最大的 tail 个（默认 20）拟合 Weibull（loc=0）；
   未知概率 = W_{j*}(d1)（alpha rank = 1）。给两种判定：
     openmax(p>0.5)：未知概率超过 0.5 就拒绝（OpenMax 原文的做法）；
     openmax(q=α)：阈值取 valid 已知样本未知概率的共形分位数，α=0.09，与完整方法同一误拒预算。
   输出 <同名>_openmax.csv。
   在 nommi 的 emb.npz 上跑，就是表 2 的 OpenMax 行（与 Energy、MLS 同一嵌入）。

用法：
  python run_6_sensitivity_openmax.py --emb OpenMax_weak/PTB_seed2_emb.npz --volt run_PTB_seed2/volt.npz
  python run_6_sensitivity_openmax.py --emb OpenMax_nommi/PTB_seed2_emb.npz --volt run_PTB_seed2/volt.npz --only openmax
"""
import argparse
import numpy as np, pandas as pd
from scipy.stats import weibull_min
from run_2_energy_mls import Scorer, conformal, metrics
from run_3_geo_clinical import knn_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', required=True); ap.add_argument('--volt', required=True)
    ap.add_argument('--only', choices=['all', 'sens', 'openmax'], default='all')
    ap.add_argument('--tail', type=int, default=20)
    a = ap.parse_args()
    z = np.load(a.emb, allow_pickle=False); S, unseen = int(z['seen']), int(z['unseen'])
    real = (z['label'] < S) | (z['split'] == 'test')
    Z, split, lab, org, rec = (z[k][real] for k in ('emb', 'split', 'label', 'org_label', 'Recording'))
    Z = Z.astype(np.float64); rec = rec.astype(str)
    tr, va, te = split == 'train', split == 'valid', split == 'test'
    sc = Scorer(Z[tr], lab[tr], S)
    y = np.where(org[te] == unseen, -1, lab[te])
    D = np.linalg.norm(Z[:, None, :] - sc.mu[None], axis=2); pred = D.argmin(1); Ds = np.sort(D, 1)
    std = lambda v: (v - v[va].mean()) / (v[va].std() + 1e-12)

    if a.only in ('all', 'sens'):
        c = np.load(a.volt, allow_pickle=False); idx = {r: i for i, r in enumerate(c['Recording'].astype(str))}
        miss = [r for r in rec if r not in idx]
        if miss: raise SystemExit(f'{a.volt}: {len(miss)} 条记录没有电压特征，例如 {miss[:3]}')
        F = c['volt'][[idx[r] for r in rec]].astype(np.float64)
        e_loc = std((Ds[:, 0] - sc.m[pred]) / sc.s[pred])
        e_geo = std(std(Ds[:, 0] / Ds[:, 1]) + std(-np.log(D.mean(1))))
        def e_volt(k):
            s = np.zeros(len(F)); s[~tr] = knn_score(F[tr], F[~tr], k); return std(s)
        EV = {k: e_volt(k) for k in (1, 2, 3, 5, 10)}
        W0, K0, A0 = (17., 5., 15.), 2, 0.09
        grid = [('w_loc', v, (v, W0[1], W0[2]), K0, A0) for v in (0, 8.5, 17, 34)] + \
               [('w_geo', v, (W0[0], v, W0[2]), K0, A0) for v in (0, 2.5, 5, 10)] + \
               [('w_clin', v, (W0[0], W0[1], v), K0, A0) for v in (0, 7.5, 15, 30)] + \
               [('k', v, W0, v, A0) for v in (1, 2, 3, 5, 10)] + \
               [('alpha', v, W0, K0, v) for v in (0.05, 0.07, 0.09, 0.11, 0.15)]
        rows = []
        for name, v, w, k, al in grid:
            s = w[0] * e_loc + w[1] * e_geo + w[2] * EV[k]
            tau = conformal(s[va], al); p = np.where(s[te] > tau, -1, pred[te])
            rows.append(dict(param=name, value=v, frozen=(w == W0 and k == K0 and al == A0), **metrics(y, p, S, s[te])))
        out = a.emb.replace('_emb.npz', '_sensitivity.csv'); pd.DataFrame(rows).to_csv(out, index=False)
        print(pd.DataFrame(rows)[['param', 'value', 'frozen', 'macro_f1', 'false_reject', 'unknown_recall']].round(4).to_string(index=False)); print('wrote', out)

    if a.only in ('all', 'openmax'):
        ok = tr & (pred == lab)
        params = []
        for j in range(S):
            d = np.sort(D[ok & (lab == j), j])[-a.tail:]
            cshape, _, scale = weibull_min.fit(d, floc=0)
            params.append((cshape, scale))
        p_unk = np.array([weibull_min.cdf(D[i, pred[i]], params[pred[i]][0], 0, params[pred[i]][1]) for i in range(len(Z))])
        rows = [dict(setting='paper_rule(mean+2std)', **metrics(y, sc.paper_rule(Z[te]), S))]
        rows.append(dict(setting='openmax(p>0.5)', **metrics(y, np.where(p_unk[te] > 0.5, -1, pred[te]), S, p_unk[te])))
        tau = conformal(p_unk[va], 0.09)
        rows.append(dict(setting='openmax(q=0.09)', **metrics(y, np.where(p_unk[te] > tau, -1, pred[te]), S, p_unk[te])))
        out = a.emb.replace('_emb.npz', '_openmax.csv'); res = pd.DataFrame(rows); res.to_csv(out, index=False)
        print(res[['setting', 'macro_f1', 'false_reject', 'unknown_recall']].round(4).to_string(index=False)); print('wrote', out)


if __name__ == '__main__':
    main()
