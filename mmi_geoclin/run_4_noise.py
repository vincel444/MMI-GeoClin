"""RQ4 噪声鲁棒性 + RQ3 推理耗时（不重新训练，需要 GPU 或耐心的 CPU）。

给测试集加高斯噪声：x + σ · (每条记录每导联的标准差) · N(0, 1)，σ 取 --levels。
- 嵌入：加载 models/<OUT>_<数据集>_seed<s>_stage2.pth，只重算 test 嵌入；train/valid 用 emb.npz 里干净的嵌入。
- 电压证据：train（已知类）参考集、valid、加噪 test 的 27 维电压特征全部由本脚本从同一个 Dataset 张量重算，
  用 train 已知类的中位数/IQR 标准化（与 add_voltage.py 相同的做法），保证加噪前后口径一致。
- 每个 σ 输出：原拒识规则（paper_rule）、final（17:5:15，k=2，α=0.09）、消融 L/G/C 的 macro-F1 等指标。
- σ=0 一行是自检：应与 run_3 的 final 行接近（差异只来自电压特征重算）。
- 同时记录 σ=0 时每条测试记录的编码器耗时和电压特征 + kNN 耗时（RQ3）。

用法（在 ~/Open_World_ECG_Classification-main 下）：
  python run_4_noise.py --dataset PTB --out_dir OpenMax_nommi --seed 2 --data_path /data/openworld/
输出：<out_dir>/<数据集>_seed<s>_noise.csv
"""
import argparse, os, time
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Subset
from dataset import ECGDataset_unseen
from resnet import resnet34_MHL
import run_1_train_mmi as R1
from run_2_energy_mls import Scorer, conformal, metrics
from run_3_geo_clinical import knn_score
from voltage_features import features
from add_voltage import COLS


def _feat(args):
    x, fs = args
    try:
        f = features(x.T, fs)                      # features() 要 (样本数, 12)
        return [f.get(c, np.nan) for c in COLS]
    except Exception:
        return [np.nan] * len(COLS)


def add_noise(x, sigma, gen):
    if sigma <= 0: return x
    sd = x.std(-1, keepdim=True)                  # 与训练时 perturb() 相同的尺度定义
    return x + sigma * sd * torch.randn(x.shape, generator=gen)


def run_split(net, dset, idx, a, fs, sigma=0.0, gen=None, need_emb=True, pool=None):
    """返回 (嵌入, 原始电压特征, 编码器秒数, 特征秒数)。"""
    ld = DataLoader(Subset(dset, idx), batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)
    E, V, t_enc, t_feat = [], [], 0.0, 0.0
    dev = next(net.parameters()).device
    for x, _ in ld:
        x = add_noise(x.float(), sigma, gen)
        if need_emb:
            t0 = time.time()
            with torch.no_grad(): E.append(net(x.to(dev)).float().cpu().numpy())
            if dev.type == 'cuda': torch.cuda.synchronize()
            t_enc += time.time() - t0
        t0 = time.time()
        V.extend(pool.map(_feat, [(xi, fs) for xi in x.numpy()], chunksize=8))
        t_feat += time.time() - t0
    return (np.concatenate(E) if E else None), np.array(V, float), t_enc, t_feat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--out_dir', required=True, help='训练输出目录，如 OpenMax_nommi 或 OpenMax_weak')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--data_path', default='../data_szhou/')
    ap.add_argument('--levels', default='0,0.05,0.1,0.2,0.3')
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--feat_workers', type=int, default=8)
    ap.add_argument('--gpu_id', type=int, default=0)
    ap.add_argument('--final_w', default='17,5,15'); ap.add_argument('--final_k', type=int, default=2)
    ap.add_argument('--final_alpha', type=float, default=0.09)
    ap.add_argument('--length_override', type=int, default=0)
    a = ap.parse_args()
    out_dir = a.out_dir.rstrip('/') + '/'
    ns = argparse.Namespace(dataset=a.dataset, data_path=a.data_path.rstrip('/') + '/', length_override=a.length_override)
    data_dir, unseen = R1.dataset_config(ns)
    S, fs = ns.seen_classes_num, ns.Hz
    tag = f'{a.dataset}_seed{a.seed}'
    run_name = os.path.basename(os.path.normpath(out_dir))
    label_csv = out_dir + f'{tag}_label_stage1.csv'
    dev = torch.device(f'cuda:{a.gpu_id}') if torch.cuda.is_available() else torch.device('cpu')

    ds = {s: ECGDataset_unseen(s, data_dir, label_csv, ns.leads, ns.length) for s in ('train', 'valid', 'test')}
    lab = {s: np.argmax(np.stack(ds[s].labels['label_vec'].values), 1) for s in ds}
    org_te = ds['test'].labels['org_label'].values.astype(np.int64)
    rec_te = ds['test'].labels['Recording'].values.astype(str)
    idx_tr = np.where(lab['train'] < S)[0]; idx_va = np.where(lab['valid'] < S)[0]; idx_te = np.arange(len(ds['test']))

    # 干净的 train/valid 嵌入取自 emb.npz（与 run_3 完全相同），并核对顺序
    z = np.load(out_dir + f'{tag}_emb.npz', allow_pickle=False)
    def pick(split, idx):
        m = np.where(z['split'] == split)[0]
        assert len(m) == len(ds[split]), f'{split} 条数不一致：emb {len(m)} vs dataset {len(ds[split])}'
        assert (z['Recording'][m].astype(str) == ds[split].labels['Recording'].values.astype(str)).all(), f'{split} 记录顺序不一致'
        return z['emb'][m][idx].astype(np.float64)
    Z_tr, Z_va = pick('train', idx_tr), pick('valid', idx_va); pick('test', idx_te)
    y_tr = lab['train'][idx_tr]
    y_te = np.where(org_te == unseen, -1, lab['test'])

    net = resnet34_MHL(input_channels=ns.leads).to(dev)
    net.load_state_dict(torch.load(f'models/{run_name}_{tag}_stage2.pth', map_location=dev)); net.eval()

    pool = Pool(a.feat_workers)
    print('计算 train/valid 电压特征 ...')
    _, V_tr, _, _ = run_split(net, ds['train'], idx_tr, a, fs, need_emb=False, pool=pool)
    _, V_va, _, _ = run_split(net, ds['valid'], idx_va, a, fs, need_emb=False, pool=pool)
    med = np.nanmedian(V_tr, 0); iqr = np.nanpercentile(V_tr, 75, 0) - np.nanpercentile(V_tr, 25, 0)
    norm = lambda V: (np.where(np.isnan(V), med, V) - med) / (iqr + 1e-9)
    F_tr, F_va = norm(V_tr), norm(V_va)

    sc = Scorer(Z_tr, y_tr, S)
    w = [float(t) for t in a.final_w.split(',')]
    rows = []
    for li, sigma in enumerate(float(t) for t in a.levels.split(',')):
        gen = torch.Generator().manual_seed(a.seed * 1000 + li)
        Z_te, V_te, t_enc, t_feat = run_split(net, ds['test'], idx_te, a, fs, sigma, gen, pool=pool)
        Z_te = Z_te.astype(np.float64); F_te = norm(V_te)
        Z = np.concatenate([Z_tr, Z_va, Z_te]); n_tr, n_va = len(Z_tr), len(Z_va)
        tr = np.zeros(len(Z), bool); tr[:n_tr] = True
        va = np.zeros(len(Z), bool); va[n_tr:n_tr + n_va] = True
        te = ~(tr | va)
        D = np.linalg.norm(Z[:, None, :] - sc.mu[None], axis=2); pred = D.argmin(1); Ds = np.sort(D, 1)
        std = lambda v: (v - v[va].mean()) / (v[va].std() + 1e-12)
        e_loc = std((Ds[:, 0] - sc.m[pred]) / sc.s[pred])
        e_geo = std(std(Ds[:, 0] / Ds[:, 1]) + std(-np.log(D.mean(1))))
        Fall = np.concatenate([F_tr, F_va, F_te]); t0 = time.time()
        v = np.zeros(len(Z)); v[~tr] = knn_score(F_tr, Fall[~tr], a.final_k); t_knn = time.time() - t0
        e_volt = std(v)
        base = dict(sigma=sigma, n_test=int(te.sum()))
        rows.append(dict(setting='paper_rule(mean+2std)', **base, **metrics(y_te, sc.paper_rule(Z_te), S)))
        for name, parts in (('final', [(w[0], e_loc), (w[1], e_geo), (w[2], e_volt)]), ('abl_L(loc)', [(w[0], e_loc)]),
                            ('abl_G(loc+geo)', [(w[0], e_loc), (w[1], e_geo)]), ('abl_C(loc+volt)', [(w[0], e_loc), (w[2], e_volt)])):
            s = sum(c * e for c, e in parts)
            tau = conformal(s[va], a.final_alpha); p = np.where(s[te] > tau, -1, pred[te])
            rows.append(dict(setting=name, **base, **metrics(y_te, p, S, s[te])))
        if li == 0:
            n = int(te.sum())
            rows.append(dict(setting='timing_ms_per_record', **base, encoder_ms=1000 * t_enc / n,
                             voltage_feature_ms=1000 * t_feat / n, knn_ms=1000 * t_knn / max(1, int((~tr).sum()))))
        print(f'σ={sigma}: ' + ', '.join(f"{r['setting']} {r.get('macro_f1', float('nan')):.4f}" for r in rows if r['sigma'] == sigma and 'macro_f1' in r))
    pool.close()
    out = out_dir + f'{tag}_noise.csv'
    pd.DataFrame(rows).to_csv(out, index=False); print('wrote', out)


if __name__ == '__main__':
    main()
