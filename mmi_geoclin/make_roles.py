"""给新 seed（如 seed 4）生成临床特征目录要用的 roles.csv（只用 CPU，几秒）。

从 emb.npz 取全部真实记录（去掉 hard negative），train 中的已知类记为 fit（用于电压特征的中位数/IQR），其余记为 eval。
用法：python make_roles.py --emb OpenMax_nommi/PTB_seed4_emb.npz --out run_PTB_seed4/roles.csv
同一个 seed 下 nommi 和 weak 的划分相同，用哪个 emb.npz 都可以（脚本会核对两者是否一致，传 --check 另一个 emb.npz）。
"""
import argparse, os
import numpy as np, pandas as pd


def roles(path):
    z = np.load(path, allow_pickle=False); S = int(z['seen'])
    split, lab, rec = z['split'].astype(str), z['label'], z['Recording'].astype(str)
    real = (lab < S) | (split == 'test')
    df = pd.DataFrame(dict(Recording=rec[real], split=split[real]))
    df['role'] = np.where((df['split'] == 'train') & (lab[real] < S), 'fit', 'eval')
    dup = df['Recording'].duplicated()
    if dup.any(): print(f'注意：{int(dup.sum())} 条重复记录名，只保留第一次出现'); df = df[~dup]
    return df


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--emb', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--check', default=None); a = ap.parse_args()
    df = roles(a.emb)
    if a.check:
        d2 = roles(a.check)
        assert set(df['Recording']) == set(d2['Recording']), '两个 emb.npz 的记录集合不同'
        assert (df.set_index('Recording')['split'] == d2.set_index('Recording')['split']).all(), '两个 emb.npz 的划分不同'
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    df[['Recording', 'role', 'split']].to_csv(a.out, index=False)
    print(f'wrote {a.out}: {len(df)} 条，fit {int((df.role == "fit").sum())}')


if __name__ == '__main__':
    main()
