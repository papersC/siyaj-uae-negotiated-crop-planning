"""Closed-loop negotiation between a planning agency and farmers with private preferences."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from landscape import *
from optimize import *
from mechanism import *

_models = {}

def load_model(kind="diffusion", seed=0):
    import torch
    from diffusion import Denoiser, CVAE
    key = (kind, seed)
    if key not in _models:
        m = Denoiser() if kind == "diffusion" else CVAE()
        m.load_state_dict(torch.load(ROOT / "models" / f"{kind}_seed{seed}.pt", map_location="cpu", weights_only=True))
        m.eval()
        _models[key] = m
    return _models[key]

def refine(inst, x, locked=None, hints=None, iterations=3, fairness=0.15):
    x = repair(inst, x, locked, hints)
    if iterations:
        x = local_search(inst, x, max_iter=iterations, locked=locked, hints=hints, fairness=fairness)
        x = repair(inst, x, locked, hints)
    return x

def candidates(method, inst, rng, locked, fixed, hints, opts):
    n = opts.get("samples", 8)
    seed = int(rng.integers(0, 2**31 - 1))
    fairness = opts.get("fairness", 0.15)
    fixed_arg = fixed if fixed is not None else inst["ref"]
    lock_arg = locked

    def start():
        x = inst["ref"].copy()
        if fixed is not None:
            x = fixed.copy()
        if lock_arg is not None and fixed is not None:
            x[lock_arg] = fixed[lock_arg]
        return x

    if method in ("diffusion", "vae"):
        from diffusion import sample_diffusion, sample_vae
        m = load_model(method, opts.get("model_seed", 0))
        if method == "diffusion":
            raw = sample_diffusion(m, inst, n, seed=seed, locked=lock_arg, fixed=fixed_arg, hints=hints,
                                   steps=opts.get("steps", 12))
        else:
            raw = sample_vae(m, inst, n, seed=seed, locked=lock_arg, fixed=fixed_arg, hints=hints)
        if opts.get("raw", False):
            return list(raw), list(raw)
        its = opts.get("refine", 3)
        return [refine(inst, x, lock_arg, hints, its, fairness) for x in raw], list(raw)

    if method == "local":
        out = []
        for s in range(n):
            if s == 0:
                x = start()
            else:
                x = rng.integers(0, K, (N, T))
                if lock_arg is not None:
                    x[lock_arg] = fixed_arg[lock_arg]
            out.append(refine(inst, x, lock_arg, hints, 30, fairness))
        return out, out

    if method == "anneal":
        out = []
        for s in range(2):
            x = start() if s == 0 else rng.integers(0, K, (N, T))
            if lock_arg is not None:
                x[lock_arg] = fixed_arg[lock_arg]
            x = anneal(inst, rng, x0=x, iterations=120, batch=24, locked=lock_arg, hints=hints, fairness=fairness)
            out.append(refine(inst, x, lock_arg, hints, 3, fairness))
        return out, out

    if method == "genetic":
        x = genetic(inst, rng, population=24, generations=60, locked=lock_arg, fixed=fixed_arg, hints=hints)
        return [refine(inst, x, lock_arg, hints, 3, fairness)], []

    if method == "greedy":
        x = greedy(inst, locked=lock_arg, fixed=fixed, hints=hints)
        return [x], []

    raise ValueError(method)

def choose(inst, cands, bonus, floors, hints, opts):
    best = None
    best_key = None
    fairness = opts.get("fairness", 0.15)
    for x in cands:
        comp, levy = transfers(inst, x, bonus=bonus, floors=floors)
        if opts.get("no_compensation", False):
            comp[:] = 0; levy[:] = 0
        elif opts.get("public_only", False):
            levy[:] = 0
        sub = subsidy(comp, levy)
        ok = feasible(inst, x) and sub <= BUDGET
        val = float(objective(inst, x, fairness=fairness) + hint_bonus(x, hints) - 0.15 * sub)
        # Prefer feasible, budget-compliant plans; then higher objective.
        key = (int(ok), -float(violation(inst, x)) - max(0, sub - BUDGET), val)
        if best is None or key > best_key:
            best = (x.copy(), comp, levy, ok)
            best_key = key
    return best

def negotiate(inst, method="diffusion", seed=0, **opts):
    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()
    outside = individual_plan(inst, private=True)
    u_out = private_utility(inst, outside)
    locked = np.zeros((N, T), bool)
    fixed = None
    hints = np.full((N, T), -1, np.int64)
    bonus = np.zeros(N, np.int64)
    floor_mask = np.zeros(N, bool)
    floor_val = np.zeros(N, np.int64)
    history = []
    max_rounds = opts.get("rounds", MAX_ROUNDS)
    use_lock = opts.get("locking", True)
    result = None
    raw_feasible = []
    diversity = []

    for rd in range(max_rounds):
        h = hints if opts.get("hints", True) else None
        cands, raw = candidates(method, inst, rng, locked if locked.any() else None,
                                fixed if locked.any() else None, h, opts)
        if method in ("diffusion", "vae") and len(raw):
            raw_feasible.extend([feasible(inst, x) for x in raw])
            if len(raw) > 1:
                diversity.append(float(np.mean([np.mean(raw[a] != raw[b])
                    for a in range(len(raw)) for b in range(a+1, len(raw))])))
        floors = (floor_mask.copy(), floor_val.copy())
        x, comp, levy, ok = choose(inst, cands, bonus, floors, h, opts)

        if not ok:
            history.append(dict(round=rd, proposed=False))
            # No admissible proposal: end negotiation and use the last admissible round if any.
            break

        net = comp - levy
        utility = private_utility(inst, x) + net
        accepted = utility >= u_out - 1e-9

        counters = {}
        for i in np.flatnonzero(~accepted):
            cp = counterproposal(inst, x, int(i))
            if cp is not None:
                counters[int(i)] = [int(cp[0]), int(cp[1])]
                hints[i, cp[0]] = cp[1]

        history.append(dict(round=rd, proposed=True, plan=x.tolist(), comp=comp.tolist(),
                            levy=levy.tolist(), accepted=accepted.astype(int).tolist(),
                            counters=counters, bonus=bonus.tolist(),
                            locked=locked[:, 0].astype(int).tolist()))

        if accepted.all():
            result = dict(status="unanimous", plan=x.copy(), active=accepted.copy(),
                          comp=comp.copy(), levy=levy.copy())
            break

        # Contract updates commitments and targeted compensation for the next round.
        if use_lock:
            locked[:] = accepted[:, None]
            fixed = x.copy()
            floor_mask = accepted.copy()
            floor_val = net.copy()
        else:
            locked[:] = False
            fixed = None
            floor_mask[:] = False

        if opts.get("escalation", True):
            bonus = bonus + np.where(~accepted, ESCALATION, 0).astype(np.int64)

    valid_hist = [h for h in history if h["proposed"]]
    if result is None and valid_hist and opts.get("partial", True):
        last = valid_hist[-1]
        x = np.array(last["plan"], np.int64)
        acc = np.array(last["accepted"], bool)
        comp = np.array(last["comp"], np.int64)
        levy = np.array(last["levy"], np.int64)
        ok, mixed, active, c, l = assemble_partial(
            inst, x, acc, outside, comp, levy, contingent=opts.get("contingent", True))
        if ok:
            result = dict(status="partial", plan=mixed, active=active, comp=c, levy=l)

    # Dissent-aware accommodation: fix dissenting farms to their declared fallback
    # and regenerate the participating farms' schedules.
    if result is None and valid_hist and opts.get("partial", True) and opts.get("accommodation", True):
        last = valid_hist[-1]
        acc = np.array(last["accepted"], bool)
        if acc.sum() >= MIN_QUORUM:
            xprev = np.array(last["plan"], np.int64)
            alock = np.repeat((~acc)[:, None], T, axis=1)
            afix = np.where(acc[:, None], xprev, outside)
            h = hints if opts.get("hints", True) else None
            cands, _ = candidates(method, inst, rng, alock, afix, h, opts)
            prev_net = np.array(last["comp"], np.int64) - np.array(last["levy"], np.int64)
            floors = (acc.copy(), prev_net)
            best = None
            for x in cands:
                if not feasible(inst, x):
                    continue
                comp, levy = transfers(inst, x, bonus=np.array(last["bonus"], np.int64),
                                       floors=floors, participants=acc)
                if opts.get("no_compensation", False):
                    comp[:] = 0; levy[:] = 0
                elif opts.get("public_only", False):
                    levy[:] = 0
                sub = subsidy(comp, levy)
                if sub > BUDGET:
                    continue
                val = float(objective(inst, x) + hint_bonus(x, h) - 0.15 * sub)
                if best is None or val > best[0]:
                    best = (val, x.copy(), comp, levy)
            if best is not None:
                _, x, comp, levy = best
                vote = private_utility(inst, x) + comp - levy >= u_out - 1e-9
                vote &= acc
                history.append(dict(round=len(valid_hist), proposed=True, accommodation=True,
                                    plan=x.tolist(), comp=comp.tolist(), levy=levy.tolist(),
                                    accepted=vote.astype(int).tolist(), counters={},
                                    bonus=last["bonus"], locked=(~acc).astype(int).tolist()))
                if np.array_equal(vote, acc):
                    result = dict(status="partial", plan=x.copy(), active=acc.copy(),
                                  comp=comp.copy(), levy=levy.copy())

    if result is None:
        result = dict(status="cancelled", plan=outside.copy(), active=np.zeros(N, bool),
                      comp=np.zeros(N, np.int64), levy=np.zeros(N, np.int64))

    result.update(history=history, outside=outside, seconds=time.perf_counter()-t_start,
                  raw_feasible=float(np.mean(raw_feasible)) if raw_feasible else np.nan,
                  diversity=float(np.mean(diversity)) if diversity else np.nan)
    return result

def epidemic(inst, x, seed=0, trials=40):
    """Independent stochastic outbreak evaluation.
    Infection spreads across adjacent farms and persists across seasons."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    sources = np.flatnonzero(inst["init"].sum(axis=1) > 0)
    total = 0.0
    prev = np.zeros((trials, N), bool)
    prev[:, sources] = True
    for t in range(T):
        infected = np.zeros((trials, N), bool)
        if t == 0:
            infected[:] = prev
        else:
            carry = 0.35 * AFF[x[:, t-1], x[:, t]] / 100
            infected |= prev & (rng.random((trials, N)) < carry[None, :])
            infected[:, sources] |= rng.random((trials, len(sources))) < 0.25
        # Three transmission waves within a season.
        for _ in range(3):
            new = infected.copy()
            for i, j in EDGES:
                p = 0.32 * AFF[x[i, t], x[j, t]] / 100
                a = infected[:, i] & (rng.random(trials) < p)
                b = infected[:, j] & (rng.random(trials) < p)
                new[:, j] |= a
                new[:, i] |= b
            infected = new
        total += infected.mean()
        prev = infected
    return total / T

def metrics(inst, res, seed=0):
    x = res["plan"]
    outside = res["outside"]
    net = res["comp"] - res["levy"]
    u = private_utility(inst, x) + net
    u0 = private_utility(inst, outside)
    w = water_use(inst, x).sum()
    w0 = water_use(inst, outside).sum()
    losses = np.maximum(u0 - u, 0)
    return dict(
        status=res["status"],
        unanimous=int(res["status"] == "unanimous"),
        agreement=int(res["status"] != "cancelled"),
        participation=float(res["active"].mean()),
        feasible=int(feasible(inst, x)),
        objective=float(objective(inst, x)),
        water=float(w / 10),
        water_saving=float(1 - w / w0),
        pest=float(pest(inst, x).mean()),
        infection=float(epidemic(inst, x, seed=seed)),
        food=float(food_use(x).sum()),
        public_return=float(farm_returns(inst, x).sum()),
        private_welfare=float(u.sum()),
        welfare_change=float((u-u0).sum()),
        harmed=float((u < u0 - 1e-8).mean()),
        max_loss=float(losses.max()),
        compensation=float(res["comp"].sum()),
        neighbour_funding=float(res["levy"].sum()),
        subsidy=float(subsidy(res["comp"], res["levy"])),
        rounds=int(sum(h["proposed"] for h in res["history"])),
        seconds=float(res["seconds"]),
        raw_feasible=res["raw_feasible"],
        diversity=res["diversity"],
    )
