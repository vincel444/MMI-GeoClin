"""Per-record voltage features for 12-lead ECGs (check 2: were PTB voltages rescaled?).

Works on either
  * the processed CSVs (one file per record, rows = samples, 12 columns), or
  * PTB-XL WFDB records (for the reference values).

Usage
  python voltage_features.py csv  --data_dir PTB_szhou_all --label_csv PTB_label_all.csv --fs 500 --out ptb_processed_voltage.csv
  python voltage_features.py wfdb --ptbxl_dir ptb-xl/1.0.3 --sel sel.csv --fs 100 --out ptbxl_raw_voltage.csv
Then: python voltage_report.py <out.csv> --label_col label   (prints per-class medians and HYP-vs-rest AUROC)

Lead order assumed I, II, III, aVR, aVL, aVF, V1..V6 (PTB-XL order). If the processed CSV has a header,
it is printed so you can confirm the order.
"""
import argparse, os, sys
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

LEADS = ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']

def bandpass(x, fs, lo=0.5, hi=40.0):
    b, a = butter(3, [lo/(fs/2), min(hi, fs/2*0.9)/(fs/2)], btype='band')
    return filtfilt(b, a, x, axis=0)

def r_peaks(sig, fs):
    # energy-based detector on the sum of absolute derivatives across leads (robust to lead polarity)
    d = np.abs(np.diff(sig, axis=0)).sum(1)
    w = max(1, int(0.08*fs)); e = np.convolve(d, np.ones(w)/w, mode='same')
    pk, _ = find_peaks(e, distance=int(0.3*fs), height=np.percentile(e, 90)*0.5)
    return pk

def features(x, fs):
    """x: (n_samples, 12) in mV. Returns dict of features."""
    x = np.asarray(x, float)
    nz = np.abs(x).sum(1) > 0                      # drop zero padding
    x = x[nz] if nz.sum() > fs else x
    raw_std = x.std(0)
    xf = bandpass(x, fs)
    pk = r_peaks(xf, fs)
    f = {'n_samples': len(x), 'rec_std_mean': raw_std.mean(), 'rec_absmax': np.abs(x).max(), 'n_beats': len(pk)}
    hw = int(0.06*fs)
    if len(pk) >= 2:
        R = np.zeros(12); S = np.zeros(12)
        for j in range(12):
            rs, ss = [], []
            for p in pk:
                seg = xf[max(0, p-hw):p+hw, j]
                if len(seg) < hw: continue
                base = np.median(xf[max(0, p-int(0.2*fs)):max(1, p-int(0.1*fs)), j]) if p > 0.2*fs else 0.0
                rs.append(seg.max()-base); ss.append(base-seg.min())
            R[j], S[j] = (np.median(rs), np.median(ss)) if rs else (np.nan, np.nan)
        for j, l in enumerate(LEADS):
            f[f'R_{l}'] = R[j]; f[f'S_{l}'] = S[j]
        f['sokolow_lyon'] = S[6] + max(R[10], R[11])          # S(V1) + max R(V5,V6)
        f['cornell'] = R[4] + S[8]                             # R(aVL) + S(V3)
        f['qrs_amp_max'] = np.nanmax(R + S)
        f['hr_bpm'] = 60*fs/np.median(np.diff(pk))
    return f

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['csv', 'wfdb'])
    ap.add_argument('--data_dir'); ap.add_argument('--label_csv')
    ap.add_argument('--ptbxl_dir'); ap.add_argument('--sel')
    ap.add_argument('--fs', type=float, required=True)
    ap.add_argument('--limit', type=int, default=0, help='max records per class (0 = all)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = []
    if a.mode == 'csv':
        lab = pd.read_csv(a.label_csv)
        lab = lab[~lab['Recording'].astype(str).str.startswith(('hardneg', 'scaling'))]
        if a.limit: lab = lab.groupby('label', group_keys=False).apply(lambda d: d.sample(min(len(d), a.limit), random_state=0))
        first = True
        for _, r in lab.iterrows():
            p = os.path.join(a.data_dir, r['Recording'])
            if not os.path.exists(p): continue
            df = pd.read_csv(p)                       # same reader as the release code (header row consumed)
            if first: print('CSV columns:', list(df.columns)[:12], 'shape', df.shape); first = False
            f = features(df.values[:, :12], a.fs); f.update(Recording=r['Recording'], label=r['label']); rows.append(f)
    else:
        import wfdb
        sel = pd.read_csv(a.sel)
        for _, r in sel.iterrows():
            rec = wfdb.rdrecord(os.path.join(a.ptbxl_dir, r['filename_lr'] if a.fs == 100 else r['filename_hr']))
            f = features(rec.p_signal, rec.fs); f.update(Recording=r['filename_lr'], label=r['c']); rows.append(f)
    pd.DataFrame(rows).to_csv(a.out, index=False); print('wrote', a.out, len(rows))

if __name__ == '__main__':
    main()
