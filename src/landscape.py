"""Synthetic UAE desert-farm landscapes driven by public NASA POWER climate data.

All farm layouts, crop economics, pest parameters, and farmer preferences are
synthetic assumptions. Climate values are the only observational inputs.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ROWS, COLS, T, K = 3, 4, 4, 5
N = ROWS * COLS
CROPS = ["Tomato", "Eggplant", "Cucumber", "Cowpea", "Pearl millet"]
BASE_MARGIN = np.array([100, 88, 92, 68, 60], dtype=float)
BASE_WATER = np.array([10, 8.5, 9, 6.5, 5], dtype=float)
FOOD = np.array([10, 9, 8, 9, 8], dtype=np.int64)
SALT = np.array([1.0, 0.65, 0.95, 0.45, 0.20])
HEAT = np.array([1.0, 0.55, 0.90, 0.50, 0.15])
AFF = np.array([
    [100, 80, 50, 20, 10],
    [80, 100, 50, 20, 10],
    [50, 50, 100, 30, 10],
    [20, 20, 30, 80, 20],
    [10, 10, 10, 20, 80],
], dtype=np.int64)
ROT = np.array([
    [12, 8, 0, 0, 0],
    [8, 12, 0, 0, 0],
    [0, 0, 12, 0, 0],
    [0, 0, 0, 10, 0],
    [0, 0, 0, 0, 10],
], dtype=np.int64)

def graph():
    edges = []
    for r in range(ROWS):
        for c in range(COLS):
            i = r * COLS + c
            if c + 1 < COLS: edges.append((i, i + 1))
            if r + 1 < ROWS: edges.append((i, i + COLS))
    return np.array(edges, dtype=np.int64)

EDGES = graph()
NEIGH = [[j for a, b in EDGES.tolist() for j in ([b] if a == i else [a] if b == i else [])] for i in range(N)]
CLIMATE = pd.read_csv(ROOT / "data" / "uae_climate_seasons.csv")

def climate_split(split):
    # Temporal split of agricultural years.
    years = {"train": [2015, 2016, 2017, 2018, 2019], "val": [2020], "test": [2021, 2022, 2023]}[split]
    return CLIMATE[CLIMATE.ag_year.isin(years)]

def make_instance(rng, split="train", scarcity=None, pref_scale=1.0):
    cl = climate_split(split)
    area = int(rng.integers(0, 6))
    years = sorted(cl.ag_year.unique())
    year = int(rng.choice(years))
    c = cl[(cl.area == area) & (cl.ag_year == year)].sort_values("season")
    temp = c.temp.to_numpy()
    rain = c.rain.to_numpy()
    heat = np.clip((temp - 20) / 16, 0, 1.2)

    # Spatially correlated synthetic salinity field.
    rr, cc = np.meshgrid(np.arange(ROWS), np.arange(COLS), indexing="ij")
    grad = rng.normal(0, 0.18) * (rr.ravel() - 1) + rng.normal(0, 0.18) * (cc.ravel() - 1.5)
    salinity = np.clip(rng.uniform(0.15, 0.55) + grad + rng.normal(0, 0.15, N), 0, 1)

    suit = np.ones((N, T, K))
    for i in range(N):
        for t in range(T):
            suit[i, t] = 1 - 0.42 * salinity[i] * SALT - 0.38 * heat[t] * HEAT
    suit *= rng.uniform(0.92, 1.08, (N, 1, K))
    margin = np.rint(BASE_MARGIN[None, None, :] * suit).astype(np.int64)

    evap = 0.80 + 0.40 * heat - np.clip(rain / 200, 0, 0.15)
    farm_eff = rng.choice([0.9, 1.0, 1.1], size=N)
    water = np.rint(BASE_WATER[None, None, :] * evap[None, :, None] * farm_eff[:, None, None] * 10).astype(np.int64)

    if scarcity is None:
        scarcity = float(rng.uniform(0.0, 1.0))
    init = np.zeros((N, K), dtype=np.int64)
    sources = rng.choice(N, size=int(rng.integers(1, 4)), replace=False)
    for s in sources:
        fam = int(rng.choice([0, 0, 2, 3]))
        init[s] = AFF[fam] // 2

    # The agency sets the quota relative to the public, uncoordinated water demand,
    # while preserving enough water for a feasible food-producing mosaic.
    public_free = greedy_independent(margin, water, init)
    public_water = water[np.arange(N)[:, None], np.arange(T)[None, :], public_free].sum(axis=0)
    floor_plan = np.array([[3 if (i + t) % 2 == 0 else 4 for t in range(T)] for i in range(N)])
    floor_water = water[np.arange(N)[:, None], np.arange(T)[None, :], floor_plan].sum(axis=0)
    reduction = 0.12 + 0.14 * scarcity
    quota = np.rint(np.maximum(public_water * (1 - reduction), floor_water * 1.20)).astype(np.int64)

    food_min = np.full(T, int(N * 8.5), dtype=np.int64)

    # Private preferences: persistent familiarity plus seasonal market preferences.
    fav = rng.integers(0, K, size=N)
    pref = rng.normal(0, 7, (N, K))
    pref[np.arange(N), fav] += rng.uniform(8, 24, N)
    seasonal = rng.normal(0, 4, (N, T, K))
    private = pref_scale * (pref[:, None, :] + seasonal)
    pest_mult = np.clip(1 + pref_scale * rng.normal(0, 0.20, N), 0.5, 1.6)

    inst = dict(margin=margin, water=water, quota=quota, init=init, food_min=food_min,
                salinity=salinity, private=private, pest_mult=pest_mult,
                area=area, year=year, scarcity=float(scarcity), temp=temp)
    inst["ref"] = reference_plan(inst)
    return inst

# Pest index in integer units: each edge contributes AFF//10 (0..10).
EDGE_AFF = AFF // 10

INC = np.zeros((len(EDGES), N), dtype=np.int64)
for _k, (_i, _j) in enumerate(EDGES):
    INC[_k, _i] = 1
    INC[_k, _j] = 1

def pest(inst, x):
    """x: (..., N, T). Returns pest exposure (..., N, T)."""
    x = np.asarray(x)
    e = EDGE_AFF[x[..., EDGES[:, 0], :], x[..., EDGES[:, 1], :]]
    out = np.einsum("ki,...kt->...it", INC, e, optimize=False)
    out = out.copy()
    ii = np.arange(N)
    out[..., :, 0] += inst["init"][ii, x[..., :, 0]] // 10
    out[..., :, 1:] += EDGE_AFF[x[..., :, :-1], x[..., :, 1:]] // 2
    return out

def farm_returns(inst, x, private=False):
    """Per-farm, per-season net returns."""
    x = np.asarray(x)
    ii = np.arange(N)[:, None]
    tt = np.arange(T)[None, :]
    v = inst["margin"][ii, tt, x].astype(float)
    p = pest(inst, x).astype(float)
    if private:
        v = v + inst["private"][ii, tt, x] - 0.5 * inst["pest_mult"][:, None] * p
    else:
        v = v - 0.5 * p
    v[..., :, 1:] -= ROT[x[..., :, :-1], x[..., :, 1:]]
    return v

def water_use(inst, x):
    x = np.asarray(x)
    return inst["water"][np.arange(N)[:, None], np.arange(T)[None, :], x].sum(axis=-2)

def food_use(x):
    return FOOD[np.asarray(x)].sum(axis=-2)

def violation(inst, x):
    w = water_use(inst, x)
    f = food_use(x)
    return np.maximum(w - inst["quota"], 0).sum(axis=-1) / 10 + np.maximum(inst["food_min"] - f, 0).sum(axis=-1) * 3

def feasible(inst, x):
    return bool(np.all(water_use(inst, x) <= inst["quota"]) and np.all(food_use(x) >= inst["food_min"]))

def greedy_independent(margin, water, init):
    x = np.zeros((N, T), dtype=np.int64)
    for t in range(T):
        score = margin[:, t].astype(float) - 0.10 * water[:, t]
        if t == 0:
            score -= 0.5 * (init // 10)
        else:
            score -= ROT[x[:, t-1]] + 0.8 * (EDGE_AFF[x[:, t-1]] // 2)
        x[:, t] = np.argmax(score, axis=1)
    return x

def individual_plan(inst, private=False):
    """Uncoordinated farm-level dynamic programming under a modest public water charge.
    Neighbour pest effects are ignored."""
    x = np.zeros((N, T), dtype=np.int64)
    for i in range(N):
        pm = inst["pest_mult"][i] if private else 1.0
        back = np.zeros((T, K), dtype=np.int64)
        for t in range(T):
            val = inst["margin"][i, t].astype(float) - 0.10 * inst["water"][i, t]
            if private:
                val += inst["private"][i, t]
            if t == 0:
                dp = val - 0.5 * pm * (inst["init"][i] // 10)
            else:
                trans = dp[:, None] - ROT - 0.5 * pm * (EDGE_AFF // 2)
                back[t] = np.argmax(trans, axis=0)
                dp = np.max(trans, axis=0) + val
        x[i, -1] = int(np.argmax(dp))
        for t in range(T - 1, 0, -1):
            x[i, t - 1] = back[t, x[i, t]]
    return x

def reference_plan(inst):
    return individual_plan(inst, private=False)

def laissez_faire(inst):
    v = inst["margin"] + inst["private"]
    x = np.zeros((N, T), dtype=np.int64)
    for t in range(T):
        score = v[:, t].copy()
        if t:
            score -= ROT[x[:, t - 1]]
        x[:, t] = np.argmax(score, axis=1)
    return x

def objective(inst, x, fairness=0.15):
    """Public planning objective; higher is better. Supports batched plans."""
    x = np.asarray(x)
    r = farm_returns(inst, x, private=False)
    total = r.sum(axis=(-2, -1))
    w = water_use(inst, x).sum(axis=-1)
    # Public value of water and pest reduction beyond private farm returns.
    score = total - 0.10 * w + 1.5 * food_use(x).sum(axis=-1) - 0.30 * pest(inst, x).sum(axis=(-2, -1))
    if fairness:
        ref = inst.get("_ref_ret")
        if ref is None:
            ref = farm_returns(inst, inst["ref"]).sum(axis=-1)
            inst["_ref_ret"] = ref
        loss = np.maximum(ref - r.sum(axis=-1), 0)
        score = score - fairness * loss.max(axis=-1) * 2
    n_bad = (water_use(inst, x) > inst["quota"]).sum(axis=-1) + (food_use(x) < inst["food_min"]).sum(axis=-1)
    return score - 20.0 * violation(inst, x) - 40.0 * n_bad
