"""Replay held-out diffusion negotiations on a local EVM and record gas."""
import os, sys, json, argparse
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from chain import *
from negotiate import *

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--instances",type=int,default=10)
    args=ap.parse_args()
    chain=LocalChain()
    rows=[]
    for i in range(args.instances):
        inst=make_instance(np.random.default_rng(900000+i),split="test")
        res=negotiate(inst,"diffusion",seed=1000+i)
        out=replay(chain,inst,res)
        out["instance"]=i
        rows.append(out)
        print(i,out["status"],out["total_gas"],out["transactions"],flush=True)
    (ROOT/"results"/"chain_runs.json").write_text(json.dumps(rows,indent=2))
    gas=pd.DataFrame([g for r in rows for g in r["gas"]])
    summary=gas.groupby("operation").gas.agg(["count","mean","min","max"]).reset_index()
    summary.to_csv(ROOT/"results"/"chain_gas.csv",index=False)
    pd.DataFrame([{k:v for k,v in r.items() if k!="gas"} for r in rows]).to_csv(
        ROOT/"results"/"chain_summary.csv",index=False)
    print(summary.to_string(index=False))

if __name__=="__main__":
    main()
