"""通用 ECG 测量特征（领域知识特征），给 add_voltage.py --set full 使用。
在 voltage_features 的 27 维电压特征基础上，再加上：
  QRS 时限（1）           -> 束支阻滞（LBBB/RBBB）
  各导联 ST 偏移 J+60ms（12）-> ST 抬高/压低（STE/STD）、心梗
  各导联 T 波幅值（12）     -> T 波异常（TAb）、ST-T 改变
  RR 节律统计（4）          -> 窦性心律不齐（SA）、心动过速/过缓、房颤
共 56 维。所有测量都基于中位心拍模板，对单个噪声心拍不敏感。"""
import numpy as np
from voltage_features import bandpass, r_peaks, features as volt_features, LEADS

VOLT_COLS = [f'R_{l}' for l in LEADS] + [f'S_{l}' for l in LEADS] + ['sokolow_lyon', 'cornell', 'qrs_amp_max']
EXTRA_COLS = ['qrs_dur_ms'] + [f'ST_{l}' for l in LEADS] + [f'T_{l}' for l in LEADS] + ['hr_bpm', 'rr_sdnn', 'rr_rmssd', 'rr_range_rel']
FULL_COLS = VOLT_COLS + EXTRA_COLS

def extra_features(x, fs):
    x = np.asarray(x, float)
    nz = np.abs(x).sum(1) > 0
    x = x[nz] if nz.sum() > fs else x
    xf = bandpass(x, fs); pk = r_peaks(xf, fs)
    out = dict.fromkeys(EXTRA_COLS, np.nan)
    a, b = int(0.25 * fs), int(0.45 * fs)
    pk = pk[(pk > a) & (pk < len(xf) - b)]
    if len(pk) < 3: return out
    rr = np.diff(pk) / fs
    out.update(hr_bpm=60 / np.median(rr), rr_sdnn=rr.std(), rr_rmssd=np.sqrt(np.mean(np.diff(rr) ** 2)) if len(rr) > 1 else np.nan,
               rr_range_rel=(rr.max() - rr.min()) / rr.mean())
    tpl = np.median(np.stack([xf[p - a:p + b] for p in pk]), 0)          # (a+b, 12) median beat, R at index a
    ms = lambda t: int(round(t * fs / 1000))
    base = np.median(tpl[a - ms(160):a - ms(80)], 0)                       # PR segment as isoelectric reference
    e = np.abs(np.diff(tpl, axis=0)).sum(1)
    w = e[a - ms(150):a + ms(150)]; thr = 0.2 * w.max()
    above = np.flatnonzero(w > thr)
    on, off = a - ms(150) + above[0], a - ms(150) + above[-1]
    out['qrs_dur_ms'] = (off - on) * 1000 / fs
    j60 = min(off + ms(60), len(tpl) - 1)
    for k, l in enumerate(LEADS): out[f'ST_{l}'] = tpl[j60, k] - base[k]
    t0, t1 = min(off + ms(80), len(tpl) - 2), min(off + ms(400), len(tpl) - 1)
    seg = tpl[t0:t1] - base
    idx = np.abs(seg).argmax(0)
    for k, l in enumerate(LEADS): out[f'T_{l}'] = seg[idx[k], k]
    return out

def full_features(x, fs):
    f = volt_features(x, fs); f.update(extra_features(x, fs)); return f
