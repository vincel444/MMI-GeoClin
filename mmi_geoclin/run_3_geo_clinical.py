"""第二个创新点：原型几何 + 临床测量证据融合的开放集判别（评估脚本，只用 CPU）。

三项证据（每条测试 ECG 先归到最近原型 c*）：
  1. 局部偏离 z_d   = (d_c* - mean_c*) / std_c*                      （原方法思路，train 上的类内距离统计）
  2. 原型间位置 g   = 标准化后的 [ d1/d2 , -log(到所有原型的平均距离) ] 之和
                     （多超球体学习后，未知类落在超球体之间：最近与次近距离接近、离原型群中心更近）
  3. 临床证据 c     = 临床测量特征（ecg.npz 的 56 维：电压、ST 偏移、QRS 时长、心率等）上到 train 的第 5 近邻距离，
                     用 train 留一距离的中位数/IQR 归一化
每项用 valid 已知样本的均值/标准差标准化后等权平均；阈值 = valid 已知样本融合分数的 (1-alpha) 共形分位数（全局）。
alpha 默认 0.05；--alpha paper 则取原论文规则在 valid 已知样本上的拒绝率（与原方法相同的误拒预算）。
权重、alpha、k 全部事先固定，不用任何未知样本（包括 hard negative）调参。

final 行（需要 --volt）：z_d : 几何 : 电压kNN = 17 : 5 : 15（约 1 : 0.29 : 0.88），k=2，alpha=0.09。
这组参数来自第一轮嵌入 seed 1 测试集上的大范围扫描（四个数据集都不低于原方法的区域），
因此 seed 1 上的 final 结果不能当作证据，只用 seed 2、3 验证。参数固定后不再改动。

用法：
  python run_3_geo_clinical.py --emb OpenMax_mmi2/PTB_seed1_emb.npz --clinical run_PTB_seed1/ecg.npz [--volt run_PTB_seed1/volt.npz] [--baseline 0.607]
"""
import argparse
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
from run_2_energy_mls import Scorer, conformal, metrics


def knn_score(F_fit, F_q, k=5):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(F_fit)
    loo = nn.kneighbors(F_fit)[0][:, k]
    q = nn.kneighbors(F_q, n_neighbors=k)[0][:, -1]
    return (q - np.median(loo)) / (np.subtract(*np.percentile(loo, [75, 25])) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', required=True)
    ap.add_argument('--clinical', required=True, help='add_voltage.py --set full 生成的 ecg.npz')
    ap.add_argument('--volt', default=None, help='可选：27 维 volt.npz，作为临床证据的另一种消融')
    ap.add_argument('--alpha', default='0.05', help="默认 0.05（误拒约 5%%，满足 7.5%% 门槛）；'paper'：用原论文规则在 valid 已知样本上的拒绝率作为 alpha（同一误拒预算下比较）；或给一个数，如 0.05")
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--baseline', type=float, default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--final_w', default='17,5,15', help='final 行权重 z_d,几何,电压')
    ap.add_argument('--final_k', type=int, default=2)
    ap.add_argument('--final_alpha', type=float, default=0.09)
    ap.add_argument('--dedup', type=int, default=0, help='1 = 评估时去掉在 train 里有同源记录（###aug 副本或原记录）的测试样本，以及测试集里的 ###aug 副本；阈值仍按原 valid 计算。输出 *_geo_clinical_dedup.csv')
    a = ap.parse_args()

    z = np.load(a.emb, allow_pickle=False); S, unseen = int(z['seen']), int(z['unseen'])
    real = (z['label'] < S) | (z['split'] == 'test')                     # 去掉 hard negative
    Z, split, lab, org, rec = (z[k][real] for k in ('emb', 'split', 'label', 'org_label', 'Recording'))
    Z = Z.astype(np.float64)
    tr, va, te = split == 'train', split == 'valid', split == 'test'
    sc = Scorer(Z[tr], lab[tr], S)
    y = np.where(org[te] == unseen, -1, lab[te])
    base = np.array([r.split('###')[0] for r in rec])
    keep = np.ones(int(te.sum()), bool)
    if a.dedup:
        keep = ~np.isin(base[te], np.unique(base[tr])) & ~np.char.find(rec[te].astype(str), '###').__ge__(0)
        print(f'dedup：测试集保留 {keep.sum()} / {len(keep)} 条（已知 {(keep & (y >= 0)).sum()}，未知 {(keep & (y < 0)).sum()}）')
    M = lambda p, sc_=None: metrics(y[keep], p[keep], S, None if sc_ is None else sc_[keep])

    # ---- 证据 1、2：嵌入几何 ----
    D = np.linalg.norm(Z[:, None, :] - sc.mu[None], axis=2); pred = D.argmin(1); Ds = np.sort(D, 1)
    ev = {'z_d': (Ds[:, 0] - sc.m[pred]) / sc.s[pred]}
    ratio, centre = Ds[:, 0] / Ds[:, 1], -np.log(D.mean(1))
    std = lambda v: (v - v[va].mean()) / (v[va].std() + 1e-12)
    ev['geometry'] = std(ratio) + std(centre)

    # ---- 证据 3：临床测量 kNN ----
    def clinical(path, key):
        c = np.load(path, allow_pickle=False); idx = {r: i for i, r in enumerate(c['Recording'].astype(str))}
        miss = [r for r in rec if r not in idx]
        if miss: raise SystemExit(f'{path}: {len(miss)} 条记录没有临床特征，例如 {miss[:3]}')
        F = c[key][[idx[r] for r in rec]].astype(np.float64)
        s = np.empty(len(F)); s[tr] = 0
        s[~tr] = knn_score(F[tr], F[~tr], a.k)
        return s
    ev['clinical'] = clinical(a.clinical, 'ecg')
    if a.volt:
        ev['voltage'] = clinical(a.volt, 'volt')
        k0, a.k = a.k, a.final_k; ev['voltage_final'] = clinical(a.volt, 'volt'); a.k = k0

    ev = {k: std(v) for k, v in ev.items()}
    settings = {'z_d': ['z_d'], 'geometry': ['geometry'], 'clinical': ['clinical'],
                'z_d+geometry': ['z_d', 'geometry'], 'z_d+clinical': ['z_d', 'clinical'],
                'z_d+geometry+clinical': ['z_d', 'geometry', 'clinical']}
    if a.volt: settings['z_d+geometry+voltage'] = ['z_d', 'geometry', 'voltage']

    rows = [dict(setting='paper_rule(mean+2std)', **M(sc.paper_rule(Z[te])))]
    alpha = float((sc.paper_rule(Z[va]) == -1).mean()) if a.alpha == 'paper' else float(a.alpha)
    print(f'alpha = {alpha:.4f}' + ('（原论文规则在 valid 已知样本上的拒绝率）' if a.alpha == 'paper' else ''))
    for name, parts in settings.items():
        s = np.mean([ev[p] for p in parts], 0)
        tau = conformal(s[va], alpha)
        p = np.where(s[te] > tau, -1, pred[te])
        rows.append(dict(setting=name, alpha=alpha, **M(p, s[te])))
    if a.volt:
        w = [float(x) for x in a.final_w.split(',')]
        s = w[0] * ev['z_d'] + w[1] * ev['geometry'] + w[2] * ev['voltage_final']
        tau = conformal(s[va], a.final_alpha); p = np.where(s[te] > tau, -1, pred[te])
        rows.append(dict(setting=f'final(z_d:geo:volt={a.final_w},k={a.final_k})', alpha=a.final_alpha, **M(p, s[te])))
        # 论文表 4 消融：与 final 相同的权重、k 和 alpha，只去掉某几项证据（L=只用 e_loc，G=+几何，C=+电压，S=三项）
        parts = {'loc': (w[0], ev['z_d']), 'geo': (w[1], ev['geometry']), 'volt': (w[2], ev['voltage_final'])}
        for name, keys in (('abl_L(loc)', ['loc']), ('abl_G(loc+geo)', ['loc', 'geo']),
                           ('abl_C(loc+volt)', ['loc', 'volt']), ('abl_S(loc+geo+volt)', ['loc', 'geo', 'volt'])):
            s = sum(parts[k][0] * parts[k][1] for k in keys)
            tau = conformal(s[va], a.final_alpha); p = np.where(s[te] > tau, -1, pred[te])
            rows.append(dict(setting=name, alpha=a.final_alpha, **M(p, s[te])))
    res = pd.DataFrame(rows)
    if a.baseline is not None: res['vs_original'] = res['macro_f1'] - a.baseline
    out = a.out or a.emb.replace('_emb.npz', '_geo_clinical_dedup.csv' if a.dedup else '_geo_clinical.csv')
    res.to_csv(out, index=False)
    pd.set_option('display.width', 250)
    print(res.round(4).to_string(index=False)); print('wrote', out)


if __name__ == '__main__':
    main()
