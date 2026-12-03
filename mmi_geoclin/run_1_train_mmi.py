"""改进版训练：领域知识 hard negative + 双视图 MMI 对比学习（阶段 1）→ 多超球体学习 + 能量间隔（阶段 2）。

和原 run_1_train.py 的区别（其余流程、划分、超参默认值都沿用原代码）：
  阶段 1：每个 batch 生成两个扰动视图 x1、x2。论文配置（run_seeds23.sh 的 weak）只用轻微噪声和小时移，不做幅值缩放和基线漂移，
  保持诊断量（diagnosis-preserving）；下面参数的默认值属于早期探索版本，会打开幅值缩放和基线漂移。
          loss = 原 SupCon+CE（视图 1） + mmi_w * InfoNCE(f(x1), f(x2))，InfoNCE 是互信息的下界，最大化它即 MMI。
  阶段 2：MHL 只用 train（valid 保持没见过，留给评估脚本定阈值、调参）；
          另外用 train 里的 hard negative 当"伪未知"，加能量间隔损失：已知样本能量压到 m_in 以下，hard negative 推到 m_out 以上。
          能量定义在原型距离上：f_c = -(d_c / rho)^2，E = -T * logsumexp(f / T)，与评估脚本一致。
  结束时用最终模型（eval 模式）导出 train/valid/test 全部嵌入到 OpenMax_mmi/<数据集>_seed<seed>_emb.npz，供 run_2_energy_mls.py 使用。

用法（每个数据集一次，seed 用原来的；数据集名与原代码一致）：
  python run_1_train_mmi.py --dataset CPSC18 --model resnet34 --batch_size 100 --lr 0.00005 --transform_type hardneg --seed 1
放在 ~/Open_World_ECG_Classification-main/ 下运行（需要原仓库的 dataset.py / resnet.py / utils.py / loss_func.py）。
"""
import argparse, os, shutil, time, warnings
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import ECGDataset_unseen
from resnet import resnet18, resnet34, resnet34_LSTM, resnet34_MHL
from utils import cal_f1s_naive, gen_label_csv_unseen_setting
from loss_func import SupConLoss, CELoss
warnings.filterwarnings('ignore')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=str, default='CPSC18', help='CPSC18 / CPSC18-STE / PTB / Georgia')
    p.add_argument('--model', type=str, default='resnet34')
    p.add_argument('--data_path', type=str, default='../data_szhou/')
    p.add_argument('--transform_type', type=str, default='hardneg')
    p.add_argument('--loss_func', type=str, default='contrastive')
    p.add_argument('--CL_alpha', type=float, default=0.6)
    p.add_argument('--CL_temp', type=float, default=0.1)
    p.add_argument('--epochs', type=int, default=200, help='阶段 1 轮数')
    p.add_argument('--epochs2', type=int, default=200, help='阶段 2 轮数')
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--batch_size', type=int, default=100)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--gpu_id', type=int, default=0)
    p.add_argument('--seed', type=int, default=1, help='决定数据划分，用原实验的 seed 才能和原方法直接比')
    p.add_argument('--trn_ratio', type=float, default=0.7)
    p.add_argument('--val_ratio', type=float, default=0.1)
    p.add_argument('--out_dir', type=str, default='./OpenMax_mmi/')
    # ---- MMI（双视图）----
    p.add_argument('--mmi_w', type=float, default=0.1, help='InfoNCE 权重；Idea11 默认 0.01，这里取大一点')
    p.add_argument('--mmi_temp', type=float, default=0.2)
    p.add_argument('--mmi_proj', type=int, default=0, help='>0：InfoNCE 加在一个 MLP 投影头上（输出维度=此值），不直接约束嵌入；0：直接用嵌入')
    p.add_argument('--noise_std', type=float, default=0.03, help='高斯噪声，相对每条记录每导联的标准差')
    p.add_argument('--scale_std', type=float, default=0.05, help='整体幅值缩放（所有导联同一个系数，保持导联间比例）')
    p.add_argument('--shift_max', type=float, default=0.1, help='最大时移（秒）')
    p.add_argument('--wander_amp', type=float, default=0.05, help='基线漂移幅度（相对标准差），频率 0.1-0.5 Hz')
    # ---- 阶段 2 能量间隔 ----
    p.add_argument('--energy_w', type=float, default=0.5, help='能量间隔损失权重；0 = 只用 MHL')
    p.add_argument('--energy_T', type=float, default=1.0)
    p.add_argument('--length_override', type=int, default=0, help='仅用于冒烟测试')
    # ---- 显存 ----
    p.add_argument('--amp', type=int, default=0, help='1 = 混合精度（fp16 autocast），前向激活显存约减半；损失仍按 fp32 计算')
    p.add_argument('--mmi_sub', type=int, default=0, help='>0：第二个视图只取 batch 中随机 N 条记录算 InfoNCE，SupCon 仍用整个 batch；0 = 全部')
    return p.parse_args()


def dataset_config(args):
    """与原 run_1_train.py 完全相同的数据集设置。"""
    args.seen_classes_num, args.Hz, args.duration, unseen = 8, 500, 30, 4
    if args.dataset == 'PTB': args.seen_classes_num, args.duration, unseen = 4, 10, 3
    if args.dataset == 'Georgia': args.seen_classes_num, args.duration, unseen = 5, 10, 3
    if args.dataset == 'CPSC18_U3': args.seen_classes_num, unseen = 6, 4
    if args.dataset == 'Georgia_U3': args.seen_classes_num, args.duration, unseen = 4, 10, 3
    args.classes = args.seen_classes_num * 2
    args.leads = 12
    args.length = args.length_override or args.Hz * args.duration
    data_dir = args.data_path + args.dataset + '_szhou_all'
    if args.dataset in ('CPSC18_U2', 'CPSC18-STE', 'CPSC18_U3'): data_dir = args.data_path + 'CPSC18_szhou_all'
    if args.dataset == 'Georgia_U3': data_dir = args.data_path + 'Georgia_szhou_all'
    return data_dir, unseen


# ------------------------------------------------------------------ 双视图扰动
def perturb(x, args):
    """生成视图：噪声、时移（论文配置），以及只在早期探索版本里打开的幅值缩放和基线漂移。不改变导联间比例、RR 节律和波形形态。x: (B, 12, L)"""
    B, C, L = x.shape
    sd = x.std(-1, keepdim=True) + 1e-6
    out = x * (1 + args.scale_std * torch.randn(B, 1, 1, device=x.device))
    out = out + args.noise_std * sd * torch.randn_like(x)
    t = torch.arange(L, device=x.device).float() / args.Hz
    f = 0.1 + 0.4 * torch.rand(B, 1, 1, device=x.device)
    ph = 2 * np.pi * torch.rand(B, 1, 1, device=x.device)
    out = out + args.wander_amp * sd * torch.sin(2 * np.pi * f * t + ph)
    smax = int(args.shift_max * args.Hz)
    if smax > 0:
        shifts = torch.randint(-smax, smax + 1, (B,))
        out = torch.stack([torch.roll(out[i], int(s), -1) for i, s in enumerate(shifts)])
    return out


def info_nce(z1, z2, temp):
    """对称 InfoNCE：同一条记录的两个视图为正对，batch 内其他记录为负对。"""
    z1, z2 = F.normalize(z1, dim=-1), F.normalize(z2, dim=-1)
    logits = z1 @ z2.t() / temp
    tgt = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))


def proto_energy(z, protos, rho, T):
    """原型距离上的能量：f_c = -(d_c/rho)^2，E = -T logsumexp(f/T)。值越大越不像任何已知类。"""
    f = -(torch.cdist(z, protos) / rho) ** 2
    return -T * torch.logsumexp(f / T, dim=1)


@torch.no_grad()
def embed(net, loader, device, stage1=False):
    net.eval(); out = []
    for x, _ in loader:
        h = net(x.to(device))
        out.append((h[0] if stage1 else h).cpu())
    return torch.cat(out)


@torch.no_grad()
def val_f1(net, loader, device, args):
    net.eval(); ys, ps = [], []
    for x, y in loader:
        _, o = net(x.to(device)); ys.append(y.numpy()); ps.append(torch.sigmoid(o).cpu().numpy())
    return float(np.mean(cal_f1s_naive(np.vstack(ys), np.vstack(ps), args)[0]))


def main():
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(f'cuda:{args.gpu_id}') if torch.cuda.is_available() else 'cpu'
    data_dir, unseen = dataset_config(args)
    os.makedirs(args.out_dir, exist_ok=True); os.makedirs('models', exist_ok=True)
    tag = f'{args.dataset}_seed{args.seed}'
    run_name = os.path.basename(os.path.normpath(args.out_dir))      # 不同输出目录的模型互不覆盖
    ck1, ck2 = f'models/{run_name}_{tag}_stage1.pth', f'models/{run_name}_{tag}_stage2.pth'

    # 划分与原代码相同（同一 seed = 同一划分）；label 0..S-1 = 已知类，S..2S-1 = 对应的 hard negative
    label_csv = args.out_dir + f'{tag}_label_stage1.csv'
    gen_label_csv_unseen_setting(data_dir, args.data_path + args.dataset + '_label_all.csv', label_csv,
                                 unseen, args.trn_ratio, args.val_ratio, args.seed, args.transform_type)
    mk = lambda split: ECGDataset_unseen(split, data_dir, label_csv, args.leads, args.length)
    ds = {s: mk(s) for s in ('train', 'valid', 'test')}
    ld = lambda s, shuffle=False: DataLoader(ds[s], batch_size=args.batch_size, shuffle=shuffle,
                                             num_workers=args.num_workers, pin_memory=True, drop_last=shuffle and len(ds[s]) > args.batch_size)

    # ---------------- 阶段 1：SupCon + hard negative + 双视图 MMI ----------------
    net = {'resnet18': resnet18, 'resnet34_LSTM': resnet34_LSTM}.get(args.model, resnet34)(input_channels=args.leads, num_classes=args.classes).to(device)
    proj = None
    if args.mmi_proj > 0:                      # SimCLR 式投影头：不变性约束只作用在投影空间，减少与 SupCon/MHL 的冲突
        net.eval()
        with torch.no_grad(): dim = net(torch.zeros(2, args.leads, args.length, device=device))[0].shape[1]
        net.train()
        proj = torch.nn.Sequential(torch.nn.Linear(dim, dim), torch.nn.ReLU(), torch.nn.Linear(dim, args.mmi_proj)).to(device)
    opt = torch.optim.Adam(list(net.parameters()) + (list(proj.parameters()) if proj else []), lr=args.lr)
    crit = SupConLoss(args.CL_alpha, args.CL_temp) if args.loss_func == 'contrastive' else CELoss()
    use_amp = bool(args.amp) and device != 'cpu'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    ac = lambda: torch.autocast('cuda', dtype=torch.float16, enabled=use_amp)
    best, t0 = -1, time.time()
    for ep in range(args.epochs):
        net.train(); tot = mm = 0
        for x, y in tqdm(ld('train', True), desc=f'stage1 ep{ep}', leave=False):
            x, y = x.to(device), y.to(device)
            with ac():
                h1, o1 = net(perturb(x, args))
                if args.mmi_w > 0:                 # mmi_w=0（对照实验）时不算第二个视图，省一半显存
                    idx = torch.randperm(x.size(0), device=x.device)[:args.mmi_sub] if 0 < args.mmi_sub < x.size(0) else None
                    h2, _ = net(perturb(x if idx is None else x[idx], args))
            h1, o1 = h1.float(), o1.float()         # 损失统一用 fp32，避免 fp16 下 exp 溢出
            if args.mmi_w > 0:
                a, b = (h1 if idx is None else h1[idx]), h2.float()
                l_mmi = info_nce(proj(a), proj(b), args.mmi_temp) if proj else info_nce(a, b, args.mmi_temp)
            else:
                l_mmi = h1.new_zeros(())
            loss = crit(h1, o1, y) + args.mmi_w * l_mmi
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item(); mm += l_mmi.item()
        f1 = val_f1(net, ld('valid'), device, args)
        print(f'stage1 ep{ep} loss {tot:.3f} mmi {mm:.3f} valid_f1 {f1:.4f}')
        if f1 > best: best = f1; torch.save({'model_state_dict': net.state_dict()}, ck1)

    # ---------------- 阶段 2：MHL（只用 train）+ 能量间隔 ----------------
    net.load_state_dict(torch.load(ck1, map_location=device)['model_state_dict'])
    S = args.seen_classes_num
    y_tr = np.argmax(np.stack(ds['train'].labels['label_vec'].values), 1)
    real = y_tr < S
    emb1 = embed(net, ld('train'), device, stage1=True)
    protos = torch.stack([emb1[torch.from_numpy(y_tr == c)].mean(0) for c in range(S)]).to(device)
    d_own = torch.cdist(emb1[torch.from_numpy(real)].to(device), protos)[torch.arange(int(real.sum())), torch.from_numpy(y_tr[real])]
    rho = d_own.median().clamp_min(1e-6)
    E0 = proto_energy(emb1[torch.from_numpy(real)].to(device), protos, rho, args.energy_T)
    m_in, m_out = torch.quantile(E0, 0.5).item(), torch.quantile(E0, 0.95).item() + args.energy_T
    print(f'stage2: rho {rho.item():.4f}  m_in {m_in:.3f}  m_out {m_out:.3f}')

    net2 = resnet34_MHL(input_channels=args.leads).to(device)
    net2.load_state_dict(net.state_dict(), strict=False)
    opt2 = torch.optim.Adam(net2.parameters(), lr=args.lr)
    lowest = float('inf')
    for ep in range(args.epochs2):
        net2.train(); tot = 0
        for x, y in tqdm(ld('train', True), desc=f'stage2 ep{ep}', leave=False):
            x = x.to(device); yi = torch.argmax(y, 1).to(device)
            with ac(): z = net2(x)
            z = z.float(); r = yi < S
            loss = z.new_zeros(())
            if r.any(): loss = loss + ((z[r] - protos[yi[r]]) ** 2).sum(1).mean()           # MHL：拉向本类原型
            if args.energy_w > 0:
                E = proto_energy(z, protos, rho, args.energy_T)
                l_e = (F.relu(E[r] - m_in) ** 2).mean() if r.any() else 0
                if (~r).any(): l_e = l_e + (F.relu(m_out - E[~r]) ** 2).mean()           # hard negative 推出已知区域
                loss = loss + args.energy_w * l_e
            opt2.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt2); scaler.update(); tot += loss.item()
        print(f'stage2 ep{ep} loss {tot:.3f}')
        if tot < lowest: lowest = tot; torch.save(net2.state_dict(), ck2)

    # ---------------- 导出嵌入 ----------------
    net2.load_state_dict(torch.load(ck2, map_location=device))
    parts = []
    for s in ('train', 'valid', 'test'):
        df = ds[s].labels
        parts.append(dict(emb=embed(net2, ld(s), device).numpy(), split=np.array([s] * len(df), dtype=str),
                          Recording=df['Recording'].values.astype(str),
                          label=np.argmax(np.stack(df['label_vec'].values), 1).astype(np.int64),
                          org_label=df['org_label'].values.astype(np.int64)))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez(args.out_dir + f'{tag}_emb.npz', seen=S, unseen=unseen, **out)
    print(f'done in {time.time() - t0:.0f}s, wrote {args.out_dir}{tag}_emb.npz')


if __name__ == '__main__':
    main()
