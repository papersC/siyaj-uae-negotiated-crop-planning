"""Run held-out planning, negotiation, ablation and sensitivity experiments."""
import os, sys, json, time, argparse
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))

METHODS = {
    "Greedy": ("greedy", {}),
    "Local search": ("local", {}),
    "Simulated annealing": ("anneal", {}),
    "Genetic algorithm": ("genetic", {}),
    "Conditional VAE": ("vae", {}),
    "Diffusion (proposed)": ("diffusion", {}),
}
ABLATIONS = {
    "Repair only": ("diffusion", {"refine": 0}),
    "No refinement or repair": ("diffusion", {"raw": True}),
    "Without commitment locking": ("diffusion", {"locking": False}),
    "Without counterproposals": ("diffusion", {"hints": False}),
    "Without compensation escalation": ("diffusion", {"escalation": False}),
    "Without compensation": ("diffusion", {"no_compensation": True}),
    "Public funding only": ("diffusion", {"public_only": True}),
    "Unanimity required": ("diffusion", {"partial": False}),
    "Single round": ("diffusion", {"rounds": 1, "partial": False}),
    "Without fairness term": ("diffusion", {"fairness": 0.0}),
}

import torch
from negotiate import *
torch.set_num_threads(1)

def serial(o):
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, np.generic): return o.item()
    raise TypeError(type(o))

def run_one(job):
    group, idx, scenario = job

    kwargs = {}
    if scenario == "moderate scarcity": kwargs["scarcity"] = 0.0
    elif scenario == "severe scarcity": kwargs["scarcity"] = 1.0
    elif scenario == "weak preferences": kwargs["pref_scale"] = 0.5
    elif scenario == "strong preferences": kwargs["pref_scale"] = 1.5
    seed = 900000 + idx + (0 if group == "main" else 1000)
    inst = make_instance(np.random.default_rng(seed), split="test", **kwargs)

    if group == "main":
        configs = list(METHODS.items()) + list(ABLATIONS.items())
    elif group == "seeds":
        configs = []
        for ms in [1, 2]:
            configs += [
                (f"Diffusion seed {ms}", ("diffusion", {"model_seed": ms})),
                (f"VAE seed {ms}", ("vae", {"model_seed": ms})),
            ]
    else:
        configs = [(k, METHODS[k]) for k in ["Local search", "Simulated annealing", "Conditional VAE", "Diffusion (proposed)"]]

    rows = []
    example = None
    if group == "main":
        outside = individual_plan(inst, private=True)
        base = dict(status="independent", plan=outside, active=np.zeros(N, bool),
                    comp=np.zeros(N, np.int64), levy=np.zeros(N, np.int64),
                    outside=outside, history=[], seconds=0.0, raw_feasible=np.nan, diversity=np.nan)
        m = metrics(inst, base, seed=idx)
        rows.append(dict(group=group, instance=idx, scenario=scenario, method="Independent farmers",
                         area=inst["area"], year=inst["year"], **m))

    for name, (method, opts) in configs:
        res = negotiate(inst, method, seed=1000 + idx, **opts)
        m = metrics(inst, res, seed=idx)
        first = next((h for h in res["history"] if h["proposed"]), None)
        if first is not None:
            x = np.array(first["plan"], np.int64)
            m.update(initial_objective=float(objective(inst, x)),
                     initial_acceptance=float(np.mean(first["accepted"])),
                     initial_water=float(water_use(inst, x).sum()/10),
                     initial_pest=float(pest(inst, x).mean()),
                     initial_subsidy=float(sum(first["comp"])-sum(first["levy"])))
        else:
            m.update(initial_objective=np.nan, initial_acceptance=np.nan,
                     initial_water=np.nan, initial_pest=np.nan, initial_subsidy=np.nan)
        m["accommodation"] = int(any(h.get("accommodation") for h in res["history"]))
        rows.append(dict(group=group, instance=idx, scenario=scenario, method=name,
                         area=inst["area"], year=inst["year"], **m))
        if group == "main" and name == "Diffusion (proposed)":
            example = dict(instance=idx, area=inst["area"], year=inst["year"],
                           salinity=inst["salinity"], quota=inst["quota"],
                           plan=res["plan"], outside=res["outside"], status=res["status"],
                           active=res["active"], comp=res["comp"], levy=res["levy"],
                           history=res["history"])
    return rows, example

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=30)
    ap.add_argument("--secondary", type=int, default=12)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = root / "results"
    out.mkdir(exist_ok=True)
    jobs = [("main", i, "default") for i in range(args.instances)]
    jobs += [("seeds", i, "default") for i in range(args.secondary)]
    for sc in ["moderate scarcity", "severe scarcity", "weak preferences", "strong preferences"]:
        jobs += [("sensitivity", i, sc) for i in range(args.secondary)]

    from multiprocessing import Pool
    rows, examples = [], []
    t0 = time.time()
    with Pool(args.workers) as pool:
        for j, (r, ex) in enumerate(pool.imap(run_one, jobs, chunksize=1)):
            rows.extend(r)
            if ex is not None: examples.append(ex)
            if (j+1) % 10 == 0 or j+1 == len(jobs):
                print(f"{j+1}/{len(jobs)} jobs, {time.time()-t0:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "experiments.csv", index=False)
    (out / "diffusion_examples.json").write_text(json.dumps(examples, default=serial, indent=1))
    (out / "experiment_config.json").write_text(json.dumps(dict(
        instances=args.instances, secondary=args.secondary, workers=args.workers,
        seconds=time.time()-t0, test_seed_start=900000), indent=2))

if __name__ == "__main__":
    main()
