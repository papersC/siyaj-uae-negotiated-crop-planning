"""Conditional diffusion and conditional VAE generators for multi-season planting plans."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, time, json, argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from landscape import *
torch.set_num_threads(2)

D = T * K
C = T * K * 4 + T + K + T + 1  # margins, water, locked crops, hints, lock mask, init, quota, salinity
STEPS = 100

def onehot_grid(x):
    # x (N,T) -> (T*K, ROWS, COLS)
    o = np.zeros((N, T, K), dtype=np.float32)
    valid = x >= 0
    ii, tt = np.nonzero(valid)
    o[ii, tt, x[ii, tt]] = 1
    return o.transpose(1, 2, 0).reshape(D, ROWS, COLS)

def decode_grid(z):
    # z (B,D,R,C) -> (B,N,T)
    z = np.asarray(z)
    b = z.shape[0]
    return z.reshape(b, T, K, N).argmax(axis=2).transpose(0, 2, 1).copy()

def encode(x):
    return onehot_grid(np.asarray(x)) * 2 - 1

def condition(inst, locked=None, fixed=None, hints=None):
    if locked is None:
        locked = np.zeros((N, T), bool)
    lk = np.full((N, T), -1, dtype=np.int64)
    if fixed is not None:
        lk[locked] = np.asarray(fixed)[locked]
    hh = np.full((N, T), -1, dtype=np.int64) if hints is None else np.asarray(hints)
    def grid(a):
        # a (N, ...) -> (... , R, C)
        a = np.asarray(a, dtype=np.float32)
        if a.ndim == 1:
            return a.reshape(1, ROWS, COLS)
        return a.reshape(N, -1).T.reshape(-1, ROWS, COLS)
    parts = [
        grid((inst["margin"] - 60) / 30),
        grid((inst["water"] - 70) / 30),
        onehot_grid(lk),
        onehot_grid(hh),
        grid(locked.astype(np.float32)),
        grid(inst["init"] / 50),
        np.broadcast_to(((inst["quota"] / N - 70) / 30)[:, None, None], (T, ROWS, COLS)).astype(np.float32),
        grid(inst["salinity"]),
    ]
    return np.concatenate(parts, axis=0).astype(np.float32)

def random_context(inst, x, rng):
    locked = np.zeros((N, T), bool)
    hints = np.full((N, T), -1, np.int64)
    mode = rng.random()
    if mode > 0.30:
        p = rng.uniform(0.1, 0.9)
        farms = rng.random(N) < p
        locked[farms] = True
        # Some individual cells may also be locked.
        if rng.random() < 0.2:
            locked |= rng.random((N, T)) < 0.1
    for i in range(N):
        if not locked[i].all() and rng.random() < 0.35:
            t = int(rng.integers(T))
            # Hints are informative but not always followed by the teacher.
            if rng.random() < 0.8:
                hints[i, t] = x[i, t]
            else:
                hints[i, t] = int(rng.integers(K))
    return locked, hints

def teacher(args):
    seed, split = args
    from optimize import repair, local_search, anneal
    rng = np.random.default_rng(seed)
    inst = make_instance(rng, split=split)
    if rng.random() < 0.5:
        x0 = repair(inst, inst["ref"])
    else:
        x0 = repair(inst, rng.integers(0, K, (N, T)))
    x = local_search(inst, x0, max_iter=25)
    if not feasible(inst, x):
        x = repair(inst, x)
    return inst, x

def build_data(n, split, seed, path):
    from multiprocessing import Pool
    xs, cs = [], []
    rng = np.random.default_rng(seed + 99)
    t0 = time.time()
    with Pool(2) as pool:
        for j, (inst, x) in enumerate(pool.imap(teacher, [(seed + i, split) for i in range(n)], chunksize=16)):
            # Two conditioning contexts per landscape increase exposure to partial locks.
            for _ in range(2):
                locked, hints = random_context(inst, x, rng)
                cs.append(condition(inst, locked, x, hints))
                xs.append(encode(x))
            if (j + 1) % 200 == 0:
                print(split, j + 1, "/", n, round(time.time() - t0, 1), flush=True)
    np.savez_compressed(path, x=np.asarray(xs, dtype=np.float16), c=np.asarray(cs, dtype=np.float16))

class Block(nn.Module):
    def __init__(self, h, dilation):
        super().__init__()
        self.c1 = nn.Conv2d(h, h, 3, padding=dilation, dilation=dilation)
        self.c2 = nn.Conv2d(h, h, 1)
        self.emb = nn.Linear(h, h)
        self.norm = nn.GroupNorm(4, h)
    def forward(self, x, e):
        y = self.c1(F.silu(self.norm(x))) + self.emb(e)[:, :, None, None]
        return x + self.c2(F.silu(y))

class Denoiser(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.inp = nn.Conv2d(D + C, h, 1)
        self.time = nn.Sequential(nn.Linear(32, h), nn.SiLU(), nn.Linear(h, h))
        self.blocks = nn.ModuleList([Block(h, d) for d in [1, 1, 2, 1]])
        self.glob = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h))
        self.out = nn.Conv2d(h, D, 1)
    def forward(self, z, t, c):
        freq = torch.exp(torch.linspace(0, 4, 16, device=z.device))
        ang = (t.float()[:, None] / STEPS) * freq[None] * 3.14159
        e = self.time(torch.cat([torch.sin(ang), torch.cos(ang)], dim=1))
        h = self.inp(torch.cat([z, c], dim=1))
        for b in self.blocks:
            h = b(h, e)
        h = h + self.glob(h.mean(dim=(2, 3)))[:, :, None, None]
        return self.out(F.silu(h))

class CVAE(nn.Module):
    def __init__(self, h=192, latent=16):
        super().__init__()
        self.latent = latent
        self.enc = nn.Sequential(nn.Linear((D + C) * N, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.mu = nn.Linear(h, latent)
        self.lv = nn.Linear(h, latent)
        self.dec = nn.Sequential(nn.Linear(C * N + latent, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, D * N))
    def encode(self, x, c):
        h = self.enc(torch.cat([x.flatten(1), c.flatten(1)], 1))
        return self.mu(h), self.lv(h).clamp(-8, 8)
    def decode(self, z, c):
        return self.dec(torch.cat([z, c.flatten(1)], 1)).view(-1, D, ROWS, COLS)

def schedule():
    # Cosine schedule.
    s = torch.linspace(0, 1, STEPS + 1)
    f = torch.cos((s + 0.008) / 1.008 * torch.pi / 2) ** 2
    ab = f / f[0]
    return ab[1:].clamp(1e-4, 0.9999)

AB = schedule()

def to_logits(out):
    b = out.shape[0]
    return out.view(b, T, K, ROWS, COLS)

def class_targets(x):
    return x.view(-1, T, K, ROWS, COLS).argmax(dim=2)

def probs_to_x(logits):
    p = torch.softmax(to_logits(logits), dim=2)
    return (2 * p - 1).view(-1, D, ROWS, COLS)

@torch.no_grad()
def sample_diffusion(model, inst, n, seed=0, locked=None, fixed=None, hints=None, steps=20, temperature=1.0):
    g = torch.Generator().manual_seed(int(seed))
    c = torch.from_numpy(condition(inst, locked, fixed, hints))[None].repeat(n, 1, 1, 1)
    z = torch.randn((n, D, ROWS, COLS), generator=g)
    mask = None
    if locked is not None and np.any(locked):
        # Build mask (T,K,N)
        mm = np.repeat(np.asarray(locked).T[:, None, :], K, axis=1).reshape(D, ROWS, COLS)
        mask = torch.from_numpy(mm.copy())[None]
        fx = np.zeros((N, T), np.int64) if fixed is None else np.asarray(fixed)
        known = torch.from_numpy(encode(fx))[None]
    ts = np.linspace(STEPS - 1, 0, steps).round().astype(int).tolist()
    for j, t in enumerate(ts):
        ab = AB[t]
        if mask is not None:
            known_noisy = ab.sqrt() * known + (1 - ab).sqrt() * torch.randn(z.shape, generator=g)
            z = torch.where(mask, known_noisy, z)
        out = model(z, torch.full((n,), int(t), dtype=torch.long), c)
        x0 = probs_to_x(out / temperature)
        eps = (z - ab.sqrt() * x0) / (1 - ab).sqrt()
        if j + 1 < len(ts):
            prev = AB[ts[j + 1]]
            # Stochastic DDIM with moderate eta.
            eta = 0.5
            sigma = eta * ((1 - prev) / (1 - ab) * (1 - ab / prev)).clamp(min=0).sqrt()
            direction = (1 - prev - sigma ** 2).clamp(min=0).sqrt()
            z = prev.sqrt() * x0 + direction * eps + sigma * torch.randn(z.shape, generator=g)
        else:
            z = x0
    x = decode_grid(z.numpy())
    if locked is not None and fixed is not None:
        x[:, locked] = np.asarray(fixed)[locked]
    return x

@torch.no_grad()
def sample_vae(model, inst, n, seed=0, locked=None, fixed=None, hints=None, temperature=1.0):
    g = torch.Generator().manual_seed(int(seed))
    c = torch.from_numpy(condition(inst, locked, fixed, hints))[None].repeat(n, 1, 1, 1)
    z = torch.randn((n, model.latent), generator=g)
    logits = to_logits(model.decode(z, c)) / temperature
    p = torch.softmax(logits, dim=2).permute(0, 3, 4, 1, 2).reshape(-1, K)
    draw = torch.multinomial(p, 1, generator=g).view(n, ROWS, COLS, T)
    x = draw.reshape(n, N, T).numpy().copy()
    if locked is not None and fixed is not None:
        x[:, locked] = np.asarray(fixed)[locked]
    return x

def train(args):
    outdir = ROOT / "models"
    outdir.mkdir(exist_ok=True)
    cache = ROOT / ".tools"
    cache.mkdir(exist_ok=True)
    trp, vap = ROOT / "data" / "train_plans.npz", ROOT / "data" / "val_plans.npz"
    if not trp.exists():
        build_data(args.ntrain, "train", 10000, trp)
    if not vap.exists():
        build_data(args.nval, "val", 50000, vap)
    tr, va = np.load(trp), np.load(vap)
    X = torch.from_numpy(tr["x"].astype(np.float32)); CC = torch.from_numpy(tr["c"].astype(np.float32))
    VX = torch.from_numpy(va["x"].astype(np.float32)); VC = torch.from_numpy(va["c"].astype(np.float32))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    history = []

    if args.model in ("diffusion", "both"):
        model = Denoiser()
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        bs = 64
        steps_per = int(np.ceil(len(X) / bs))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per)
        best = float("inf")
        t0 = time.time()
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(len(X))
            losses = []
            for s in range(0, len(X), bs):
                idx = perm[s:s+bs]
                x, c = X[idx], CC[idx]
                t = torch.randint(0, STEPS, (len(idx),))
                ab = AB[t][:, None, None, None]
                z = ab.sqrt() * x + (1-ab).sqrt() * torch.randn_like(x)
                out = model(z, t, c)
                loss = F.cross_entropy(to_logits(out).transpose(1, 2), class_targets(x))
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
                losses.append(loss.item())
            model.eval()
            with torch.no_grad():
                gen = torch.Generator().manual_seed(123)
                vl = []
                for s in range(0, len(VX), 128):
                    x, c = VX[s:s+128], VC[s:s+128]
                    t = torch.randint(0, STEPS, (len(x),), generator=gen)
                    ab = AB[t][:, None, None, None]
                    z = ab.sqrt()*x + (1-ab).sqrt()*torch.randn(x.shape, generator=gen)
                    vl.append(F.cross_entropy(to_logits(model(z,t,c)).transpose(1, 2), class_targets(x)).item())
            v = float(np.mean(vl))
            history.append(dict(model="diffusion", epoch=ep+1, train=float(np.mean(losses)), val=v))
            print(history[-1], round(time.time()-t0,1), flush=True)
            if v < best:
                best = v
                torch.save(model.state_dict(), outdir / f"diffusion_seed{args.seed}.pt")

    if args.model in ("vae", "both"):
        model = CVAE()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        bs = 64
        best = float("inf")
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(len(X))
            losses = []
            for s in range(0, len(X), bs):
                idx = perm[s:s+bs]
                x, c = X[idx], CC[idx]
                mu, lv = model.encode(x, c)
                z = mu + torch.randn_like(mu) * torch.exp(0.5*lv)
                out = model.decode(z, c)
                rec = F.cross_entropy(to_logits(out).transpose(1, 2), class_targets(x))
                kl = -0.5 * torch.mean(1 + lv - mu.square() - lv.exp())
                loss = rec + 0.02 * kl
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
            model.eval()
            with torch.no_grad():
                mu, lv = model.encode(VX, VC)
                out = model.decode(mu, VC)
                v = float(F.cross_entropy(to_logits(out).transpose(1, 2), class_targets(VX)))
            history.append(dict(model="vae", epoch=ep+1, train=float(np.mean(losses)), val=v))
            print(history[-1], flush=True)
            if v < best:
                best = v
                torch.save(model.state_dict(), outdir / f"vae_seed{args.seed}.pt")
    (ROOT / "results").mkdir(exist_ok=True)
    hp = ROOT / "results" / f"training_{args.model}_seed{args.seed}.json"
    hp.write_text(json.dumps(history, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntrain", type=int, default=1200)
    ap.add_argument("--nval", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", choices=["diffusion","vae","both"], default="both")
    train(ap.parse_args())
