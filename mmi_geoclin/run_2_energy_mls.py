"""基于多原型距离的 Energy-MLS 融合开放集判别（评估脚本）。

输入：run_1_train_mmi.py 导出的 OpenMax_mmi/<数据集>_seed<seed>_emb.npz。
每条测试 ECG：
  1. 算到所有已知类原型的欧氏距离 d_c，最近类 c* 作为已知类预测。
  2. 三项开放集证据：
     z_d  = (d_c* - mean_c*) / std_c*            （train 上该类样本到本类中心距离的均值、标准差）
     E    = -T * logsumexp(f / T)，f_c = -(d_c / rho)^2   （综合所有原型；rho = train 本类距离中位数，消掉尺度）
     MLS  = max_c cos(z, mu_c)                     （最大原型 logit，用余弦，和欧氏距离提供不同信息）
     E、MLS 用 valid 已知样本的均值/标准差标准化为 z_E、z_MLS。
  3. S_open = w_d*z_d + w_E*z_E - w_M*z_MLS；S_open 超过最近类 c* 的阈值 tau_c* 则判为 unknown。
     tau_c = valid 中被预测为 c 的已知样本 S_open 的 (1-alpha) 共形分位数（样本少于 20 时用全体 valid 的分位数）。

调参只用 valid，不碰 test：valid 已知样本 + valid 的 hard negative（伪未知），二折交叉：
  一折定阈值、另一折算 macro-F1（已知类 + 伪未知）和误拒率，交换后取平均；在误拒率 <= --max_fr 的组合里取 macro-F1 最高。
网格：T ∈ {0.5,1,2,5,10,20,50}，阈值方式 ∈ {按类, 全局}，w_E、w_M ∈ {0,0.25,0.5,1}，w_d = 1，alpha ∈ {0.02,0.05,0.08,0.1}。
消融（每种设置在自己的参数空间里用同样的方法调参）：原论文规则、仅距离、仅 Energy、仅 MLS、距离+Energy、距离+MLS、三者融合。

用法：python run_2_energy_mls.py --emb OpenMax_mmi/CPSC18_seed1_emb.npz [--baseline 0.678]
"""
import argparse, itertools, json
import numpy as np, pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

# 能量温度要和类间 (d/rho)^2 的差距同量级，否则 logsumexp 只剩最近一项、能量退化成最近距离（第一轮结果的问题）
TS, WS, ALPHAS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0], [0.0, 0.25, 0.5, 1.0], [0.02, 0.05, 0.08, 0.10]
SETTINGS = {                       # 名称: (是否用距离, 是否用 Energy, 是否用 MLS)
    'distance_only': (1, 0, 0), 'energy_only': (0, 1, 0), 'mls_only': (0, 0, 1),
    'distance+energy': (1, 1, 0), 'distance+mls': (1, 0, 1), 'distance+energy+mls': (1, 1, 1)}


class Scorer:
    def __init__(self, Z_tr, y_tr, S):
        self.S = S
        self.mu = np.stack([Z_tr[y_tr == c].mean(0) for c in range(S)])
        d_own = np.linalg.norm(Z_tr - self.mu[y_tr], axis=1)
        self.m = np.array([d_own[y_tr == c].mean() for c in range(S)])
        self.s = np.array([d_own[y_tr == c].std() + 1e-12 for c in range(S)])
        self.rho = np.median(d_own) + 1e-12

    def raw(self, Z, T):
        D = np.linalg.norm(Z[:, None, :] - self.mu[None], axis=2)
        pred = D.argmin(1); dmin = D[np.arange(len(Z)), pred]
        zd = (dmin - self.m[pred]) / self.s[pred]
        E = -T * logsumexp(-(D / self.rho) ** 2 / T, axis=1)
        cos = (Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)) @ (self.mu / np.linalg.norm(self.mu, axis=1, keepdims=True)).T
        return pred, dmin, zd, E, cos.max(1)

    def paper_rule(self, Z):
        pred, dmin, *_ = self.raw(Z, 1.0)
        return np.where(dmin > self.m[pred] + 2 * self.s[pred], -1, pred)


def conformal(x, alpha):
    n = len(x); r = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if r > n else np.sort(x)[r - 1]


def thresholds(s_ref, pred_ref, alpha, S, mode='class'):
    """class：每类一个阈值；global：所有类共用一个阈值。
    注意按类阈值下，任何只依赖最近距离的单调变换（z_d、退化的能量）给出完全相同的判决，所以两种都试，在 valid 上选。"""
    glob = conformal(s_ref, alpha)
    if mode == 'global': return np.full(S, glob)
    return np.array([conformal(s_ref[pred_ref == c], alpha) if (pred_ref == c).sum() >= 20 else glob for c in range(S)])


def open_score(parts, stats, w):
    _, _, zd, E, M = parts; (eμ, eσ), (mμ, mσ) = stats
    return w[0] * zd + w[1] * (E - eμ) / eσ - w[2] * (M - mμ) / mσ


def metrics(y_true, y_pred, S, score=None):
    """y_true / y_pred 里 -1 表示 unknown。"""
    known = y_true >= 0; labels = list(range(S)) + [-1]
    out = dict(macro_f1=f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0),
               weighted_f1=f1_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0),
               accuracy=accuracy_score(y_true, y_pred),
               known_acc=accuracy_score(y_true[known], y_pred[known]),
               known_macro_f1=f1_score(y_true, y_pred, labels=list(range(S)), average='macro', zero_division=0),
               false_reject=float((y_pred[known] == -1).mean()))
    if (~known).any():
        out['unknown_recall'] = float((y_pred[~known] == -1).mean())
        out['unknown_as_known'] = 1 - out['unknown_recall']
        if score is not None: out['auroc'] = roc_auc_score((~known).astype(int), score)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', required=True)
    ap.add_argument('--max_fr', type=float, default=0.075, help='调参时 valid 上允许的最大误拒率')
    ap.add_argument('--baseline', type=float, default=None, help='原方法 test macro-F1，用于对比')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    z = np.load(a.emb, allow_pickle=False); S, unseen = int(z['seen']), int(z['unseen'])
    Z, split, lab, org = z['emb'].astype(np.float64), z['split'], z['label'], z['org_label']
    tr = (split == 'train') & (lab < S); vk = (split == 'valid') & (lab < S); vh = (split == 'valid') & (lab >= S)
    te = split == 'test'
    sc = Scorer(Z[tr], lab[tr], S)
    y_te = np.where(org[te] == unseen, -1, lab[te])
    rng = np.random.default_rng(0)
    fold_k = rng.permutation(vk.sum()) % 2; fold_h = rng.permutation(vh.sum()) % 2

    cache = {}
    def parts_for(T):
        if T not in cache:
            P = {k: sc.raw(Z[m], T) for k, m in (('vk', vk), ('vh', vh), ('te', te))}
            E, M = P['vk'][3], P['vk'][4]
            cache[T] = (P, ((E.mean(), E.std() + 1e-12), (M.mean(), M.std() + 1e-12)))
        return cache[T]

    def valid_cv(T, w, alpha, mode):
        P, st = parts_for(T); sk, sh = open_score(P['vk'], st, w), open_score(P['vh'], st, w)
        pk, ph, yk = P['vk'][0], P['vh'][0], lab[vk]
        f1s, frs = [], []
        for f in (0, 1):
            ref, ek, eh = fold_k == f, fold_k != f, fold_h != f
            tau = thresholds(sk[ref], pk[ref], alpha, S, mode)
            pred_k = np.where(sk[ek] > tau[pk[ek]], -1, pk[ek]); pred_h = np.where(sh[eh] > tau[ph[eh]], -1, ph[eh])
            yt = np.concatenate([yk[ek], -np.ones(eh.sum(), int)]); yp = np.concatenate([pred_k, pred_h])
            f1s.append(f1_score(yt, yp, labels=list(range(S)) + [-1], average='macro', zero_division=0)); frs.append((pred_k == -1).mean())
        return float(np.mean(f1s)), float(np.mean(frs))

    rows, chosen = [], {}
    # 原论文规则（同一嵌入上复现，作为对照）
    p = sc.paper_rule(Z[te]); rows.append(dict(setting='paper_rule(mean+2std)', **metrics(y_te, p, S)))
    for name, (ud, ue, um) in SETTINGS.items():
        grid = itertools.product(TS if (ue or um) else [1.0], WS[1:] if ue and ud else ([1.0] if ue else [0.0]),
                                 WS[1:] if um and ud else ([1.0] if um else [0.0]), ALPHAS, ['class', 'global'])
        best = None
        for T, we, wm, alpha, mode in grid:
            w = (float(ud), we, wm)
            f1, fr = valid_cv(T, w, alpha, mode)
            key = (fr <= a.max_fr, f1 if fr <= a.max_fr else -fr)
            if best is None or key > best[0]: best = (key, dict(T=T, w_d=w[0], w_E=we, w_M=wm, alpha=alpha, threshold=mode, valid_f1=f1, valid_fr=fr))
        prm = best[1]; chosen[name] = prm
        P, st = parts_for(prm['T']); w = (prm['w_d'], prm['w_E'], prm['w_M'])
        tau = thresholds(open_score(P['vk'], st, w), P['vk'][0], prm['alpha'], S, prm['threshold'])
        s_te = open_score(P['te'], st, w); pred = np.where(s_te > tau[P['te'][0]], -1, P['te'][0])
        rows.append(dict(setting=name, **metrics(y_te, pred, S, s_te), **{f'param_{k}': v for k, v in prm.items()}))
    res = pd.DataFrame(rows)
    if a.baseline is not None: res['vs_original'] = res['macro_f1'] - a.baseline
    out = a.out or a.emb.replace('_emb.npz', '_energy_mls.csv')
    res.to_csv(out, index=False); json.dump(chosen, open(out.replace('.csv', '_params.json'), 'w'), indent=1)
    pd.set_option('display.width', 250)
    print(res.round(4).to_string(index=False)); print('wrote', out)


if __name__ == '__main__':
    main()
