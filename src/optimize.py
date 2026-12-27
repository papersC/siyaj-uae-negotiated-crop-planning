"""Search baselines and feasibility repair for landscape planting plans."""
import numpy as np
from landscape import *

def hint_bonus(x, hints):
    if hints is None:
        return np.zeros(np.asarray(x).shape[:-2])
    return 18.0 * ((np.asarray(x) == hints) & (hints >= 0)).sum(axis=(-2, -1))

def score(inst, x, hints=None, fairness=0.15):
    return objective(inst, x, fairness=fairness) + hint_bonus(x, hints)

def repair(inst, x, locked=None, hints=None):
    """Greedy feasibility repair. Locked entries are never changed."""
    x = np.array(x, dtype=np.int64, copy=True)
    if locked is None:
        locked = np.zeros((N, T), dtype=bool)
    for _ in range(4 * N * T):
        w = water_use(inst, x)
        f = food_use(x)
        bad_w = w > inst["quota"]
        bad_f = f < inst["food_min"]
        if not bad_w.any() and not bad_f.any():
            return x
        t = int(np.argmax(np.maximum(w - inst["quota"], 0) / 10 + np.maximum(inst["food_min"] - f, 0) * 3))
        cand = []
        for i in range(N):
            if locked[i, t]:
                continue
            for k in range(K):
                if k != x[i, t]:
                    y = x.copy()
                    y[i, t] = k
                    cand.append(y)
        if not cand:
            return x
        cand = np.stack(cand)
        v = violation(inst, cand)
        cur = violation(inst, x)
        improving = v < cur - 1e-9
        if not improving.any():
            # Try another violated season before giving up.
            moved = False
            for t2 in range(T):
                if t2 == t: continue
                c2 = []
                for i in range(N):
                    if locked[i, t2]: continue
                    for k in range(K):
                        if k != x[i, t2]:
                            y = x.copy(); y[i, t2] = k; c2.append(y)
                if c2:
                    c2 = np.stack(c2)
                    v2 = violation(inst, c2)
                    if (v2 < cur - 1e-9).any():
                        cand, v, improving = c2, v2, v2 < cur - 1e-9
                        moved = True
                        break
            if not moved:
                return x
        sc = score(inst, cand, hints)
        sc[~improving] = -np.inf
        x = cand[int(np.argmax(sc))]
    return x

def all_neighbors(x, locked=None):
    cells = [(i, t) for i in range(N) for t in range(T) if locked is None or not locked[i, t]]
    cand, moves = [], []
    for i, t in cells:
        for k in range(K):
            if k != x[i, t]:
                moves.append((i, t, k))
    if not moves:
        return np.empty((0, N, T), dtype=np.int64)
    cand = np.repeat(np.asarray(x)[None], len(moves), axis=0)
    m = np.array(moves)
    cand[np.arange(len(m)), m[:, 0], m[:, 1]] = m[:, 2]
    return cand

def local_search(inst, x, rng=None, max_iter=30, locked=None, hints=None, fairness=0.15):
    x = np.array(x, dtype=np.int64, copy=True)
    cur = float(score(inst, x, hints, fairness))
    for _ in range(max_iter):
        cand = all_neighbors(x, locked)
        if len(cand) == 0: break
        sc = score(inst, cand, hints, fairness)
        j = int(np.argmax(sc))
        if sc[j] <= cur + 1e-8: break
        x = cand[j].copy()
        cur = float(sc[j])
    return x

def greedy(inst, locked=None, fixed=None, hints=None):
    """Season-by-season greedy construction."""
    x = inst["ref"].copy() if fixed is None else np.array(fixed, copy=True)
    if locked is None:
        locked = np.zeros((N, T), bool)
    # Start from the public reference plan; repair restores feasibility afterwards.
    for t in range(T):
        for i in range(N):
            if locked[i, t]: continue
            cand = np.repeat(x[None], K, axis=0)
            cand[:, i, t] = np.arange(K)
            x = cand[int(np.argmax(score(inst, cand, hints)))].copy()
    return repair(inst, x, locked, hints)

def anneal(inst, rng, x0=None, iterations=120, batch=24, locked=None, hints=None,
           t0=18.0, t1=0.5, fairness=0.15):
    """Batched simulated annealing: each iteration evaluates a batch of random moves."""
    x = inst["ref"].copy() if x0 is None else np.array(x0, dtype=np.int64, copy=True)
    free = np.array([(i, t) for i in range(N) for t in range(T) if locked is None or not locked[i, t]], dtype=int)
    if len(free) == 0:
        return x
    cur = float(score(inst, x, hints, fairness))
    best, best_s = x.copy(), cur
    for it in range(iterations):
        temp = t0 * (t1 / t0) ** (it / max(1, iterations - 1))
        cand = np.repeat(x[None], batch, axis=0)
        idx = free[rng.integers(0, len(free), batch)]
        new = (cand[np.arange(batch), idx[:, 0], idx[:, 1]] + rng.integers(1, K, batch)) % K
        cand[np.arange(batch), idx[:, 0], idx[:, 1]] = new
        # A quarter of proposals swap two farms in the same season, preserving crop mix.
        for b in range(0, batch, 4):
            i, t = free[rng.integers(0, len(free))]
            j = int(rng.integers(0, N))
            if locked is None or not locked[j, t]:
                cand[b] = x
                cand[b, i, t], cand[b, j, t] = x[j, t], x[i, t]
        sc = score(inst, cand, hints, fairness)
        j = int(np.argmax(sc))
        if sc[j] > best_s:
            best, best_s = cand[j].copy(), float(sc[j])
        if sc[j] >= cur or rng.random() < np.exp((sc[j] - cur) / max(temp, 1e-6)):
            x, cur = cand[j].copy(), float(sc[j])
        else:
            # Occasionally accept a random move to escape local optima.
            q = int(rng.integers(0, batch))
            if rng.random() < np.exp(min(0, (sc[q] - cur) / max(temp, 1e-6))):
                x, cur = cand[q].copy(), float(sc[q])
    return best

def genetic(inst, rng, population=24, generations=60, locked=None, fixed=None, hints=None):
    pop = []
    for p in range(population):
        if p == 0:
            x = inst["ref"].copy()
        elif p == 1:
            x = greedy(inst, locked, fixed, hints)
        else:
            x = rng.integers(0, K, (N, T))
        if locked is not None and fixed is not None:
            x[locked] = fixed[locked]
        pop.append(x)
    pop = np.array(pop)
    for g in range(generations):
        sc = score(inst, pop, hints)
        order = np.argsort(-sc)
        pop, sc = pop[order], sc[order]
        new = [pop[e].copy() for e in range(4)]
        while len(new) < population:
            def tour():
                a, b = rng.integers(0, population, 2)
                return pop[a] if a < b else pop[b]
            p1, p2 = tour(), tour()
            mask = rng.random((N, T)) < 0.5
            if rng.random() < 0.5:
                mask[:] = rng.random((N, 1)) < 0.5
            child = np.where(mask, p1, p2)
            mut = rng.random((N, T)) < (0.06 if g < generations * 0.7 else 0.03)
            child[mut] = rng.integers(0, K, mut.sum())
            if locked is not None and fixed is not None:
                child[locked] = fixed[locked]
            new.append(child)
        pop = np.array(new)
    sc = score(inst, pop, hints)
    return repair(inst, pop[int(np.argmax(sc))], locked, hints)
