"""Create summary tables, paired statistical tests and publication figures."""
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, FancyBboxPatch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from landscape import *
from run_experiments import METHODS, ABLATIONS

OUT=ROOT/"results"
FIG=ROOT/"paper"/"figures"
FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.spines.top":False,
                     "axes.spines.right":False,"pdf.fonttype":42,"savefig.bbox":"tight"})

def save(fig,name):
    fig.savefig(FIG/f"{name}.pdf")
    fig.savefig(FIG/f"{name}.png",dpi=180)
    plt.close(fig)

def main():
    d=pd.read_csv(OUT/"experiments.csv")
    d.loc[d.method=="Independent farmers","agreement"]=np.nan
    main=d[d.group=="main"]
    metrics=[c for c in d.select_dtypes("number").columns if c not in ("instance","area","year")]
    summary=main.groupby("method",sort=False)[metrics].agg(["mean","std"])
    summary.to_csv(OUT/"summary.csv")
    m=main.groupby("method",sort=False)[metrics].mean()

    prop=main[main.method=="Diffusion (proposed)"].set_index("instance").sort_index()
    tests=[]
    rng=np.random.default_rng(0)
    for other in list(METHODS)[:-1]+list(ABLATIONS):
        b=main[main.method==other].set_index("instance").sort_index()
        for metric in ["objective","agreement","water_saving","infection","initial_objective"]:
            diff=(prop[metric]-b[metric]).to_numpy(float)
            diff=diff[np.isfinite(diff)]
            boot=rng.choice(diff,(5000,len(diff)),replace=True).mean(axis=1)
            p=1.0 if np.allclose(diff,0) else float(wilcoxon(diff).pvalue)
            tests.append(dict(comparison=other,metric=metric,n=len(diff),difference=float(diff.mean()),
                              ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),p=p))
    tests=pd.DataFrame(tests)
    # Holm correction within each metric across all comparisons.
    for metric,g in tests.groupby("metric"):
        order=g.p.sort_values().index
        adjusted=np.maximum.accumulate([min(1,(len(order)-j)*tests.loc[idx,"p"]) for j,idx in enumerate(order)])
        tests.loc[order,"p_holm"]=adjusted
    tests.to_csv(OUT/"paired_tests.csv",index=False)

    sens=d[d.group=="sensitivity"].groupby(["scenario","method"],sort=False)[metrics].mean()
    sens.to_csv(OUT/"sensitivity_summary.csv")

    # Training-seed comparison on the same secondary subset.
    seed_rows=[]
    base=main[(main.instance<12)&main.method.isin(["Diffusion (proposed)","Conditional VAE"])].copy()
    for _,r in pd.concat([base,d[d.group=="seeds"]]).iterrows():
        name=r["method"]
        kind="Diffusion" if name.startswith("Diffusion") else "VAE"
        seed=int(name.split()[-1]) if "seed" in name else 0
        seed_rows.append(dict(kind=kind,seed=seed,objective=r.objective,agreement=r.agreement,
                              water_saving=r.water_saving,infection=r.infection))
    seeds=pd.DataFrame(seed_rows).groupby(["kind","seed"]).mean().reset_index()
    seeds.to_csv(OUT/"seed_summary.csv",index=False)

    # Figure 1: workflow.
    fig,ax=plt.subplots(figsize=(7.16,2.9))
    ax.set_xlim(0,10); ax.set_ylim(0,4); ax.axis("off")
    boxes=[
        (0.05,2.45,"#e8f1f5",["1. Public inputs","Climate and salinity","Water and food targets"]),
        (2.60,2.45,"#dcecdf",["2. Conditional diffusion","Multi-season plans","Repair and refinement"]),
        (5.15,2.45,"#fff0d6",["3. Smart contract","Check constraints","Compute transfers"]),
        (7.70,2.45,"#f3e5ef",["4. Farmers","Accept or reject","Private preferences"]),
        (7.70,0.15,"#fff0d6",["5a. If dissent remains","Lock accepted plans","Raise dissenters' offers"]),
        (5.15,0.15,"#dcecdf",["6a. Replanning","Preserve commitments","Use counterproposals"]),
        (2.60,0.15,"#fff0d6",["5b. Ratification","Unanimous agreement","or partial agreement"]),
        (0.05,0.15,"#e8f1f5",["6b. Settlement","Inspect each season","Pay or forfeit funds"]),
    ]
    for x,y,c,t in boxes:
        ax.add_patch(FancyBboxPatch((x,y),2.25,1.35,boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=c,edgecolor="#444444",linewidth=.7))
        ax.text(x+1.125,y+.675,chr(10).join(t),ha="center",va="center",fontsize=7.1,linespacing=1.4)
    def arrow(a,b):
        ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="->",lw=1,color="#333333"))
    for x in [2.30,4.85,7.40]:
        arrow((x,3.12),(x+.30,3.12))
    arrow((8.82,2.45),(8.82,1.50))
    arrow((7.70,.82),(7.40,.82))
    ax.plot([6.27,6.27,4.40],[1.50,1.85,1.85],color="#333333",lw=1)
    arrow((4.40,1.85),(4.40,2.45))
    # Branch from the contract to ratification.
    ax.plot([8.05,8.05,3.72,3.72],[2.45,2.22,2.22,1.50],color="#555555",lw=.9,ls="--")
    arrow((3.72,1.65),(3.72,1.50))
    arrow((2.60,.82),(2.30,.82))
    save(fig,"fig1_framework")

    # Figure 2: example landscape. Choose first unanimous example with multiple rounds.
    examples=json.loads((OUT/"diffusion_examples.json").read_text())
    ex=next((e for e in examples if e["status"]=="unanimous" and len(e["history"])>1),examples[0])
    colors=["#d55e00","#cc79a7","#56b4e9","#e6c84f","#009e73"]
    cmap=ListedColormap(colors)
    fig,axes=plt.subplots(2,4,figsize=(7.16,3.15))
    for row,key in enumerate(["outside","plan"]):
        x=np.array(ex[key])
        for t in range(T):
            ax=axes[row,t]
            grid=x[:,t].reshape(ROWS,COLS)
            ax.imshow(grid,cmap=cmap,vmin=0,vmax=4)
            for r in range(ROWS):
                for c in range(COLS):
                    ax.text(c,r,str(r*COLS+c+1),ha="center",va="center",fontsize=7,
                            color="white" if grid[r,c] in (0,4) else "black")
            ax.set_xticks([]); ax.set_yticks([])
            if row==0: ax.set_title(["Oct--Dec","Jan--Feb","Mar--Apr","May--Jun"][t].replace("--","–"),fontsize=8.5)
            if t==0: ax.set_ylabel("Independent" if row==0 else "Negotiated",fontsize=8.5)
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,CROPS)],
               loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(.5,-.02))
    fig.tight_layout(rect=(0,.06,1,1))
    save(fig,"fig2_landscape")

    # Figure 3: comparison.
    names=["Independent farmers"]+list(METHODS)
    short=["Independent","Greedy","Local search","Annealing","Genetic","CVAE","Diffusion"]
    fig,axes=plt.subplots(1,3,figsize=(7.16,2.65))
    specs=[("agreement","Agreement rate","#4c78a8"),
           ("water_saving","Irrigation reduction","#59a14f"),
           ("infection","Simulated infection rate","#e15759")]
    for ax,(metric,title,col) in zip(axes,specs):
        vals=[m.loc[n,metric] for n in names]
        cs=[col if n!="Diffusion (proposed)" else "#222222" for n in names]
        ax.barh(np.arange(len(names)),np.nan_to_num(vals),color=cs,height=.7)
        ax.set_yticks(np.arange(len(names)))
        ax.set_yticklabels(short if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_title(title,fontsize=9)
        ax.grid(axis="x",alpha=.25)
        ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig,"fig3_comparison")

    # Figure 4: ablations and sensitivity.
    fig,axes=plt.subplots(1,2,figsize=(7.16,3.0),gridspec_kw={"width_ratios":[1.15,1]})
    ab=["Diffusion (proposed)"]+list(ABLATIONS)
    labels=["Full method","Repair only","Raw diffusion","No locking/floors","No counterproposals",
            "No escalation","No compensation","Public funding only","Unanimity only","Single round","No fairness term"]
    axes[0].barh(range(len(ab)),[m.loc[n,"agreement"] for n in ab],
                 color=["#222222"]+["#76b7b2"]*(len(ab)-1),height=.72)
    axes[0].set_yticks(range(len(ab))); axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis(); axes[0].set_xlim(0,1)
    axes[0].set_xlabel("Agreement rate")
    axes[0].set_title("(a) Ablations",fontsize=9)
    scenarios=["moderate scarcity","severe scarcity","weak preferences","strong preferences"]
    for name,marker in zip(["Local search","Simulated annealing","Conditional VAE","Diffusion (proposed)"],["o","s","^","D"]):
        axes[1].plot(range(4),[sens.loc[(s,name),"agreement"] for s in scenarios],marker=marker,
                     label=name.replace(" (proposed)",""),lw=1.2,ms=4)
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels(["Moderate\nwater cut","Severe\nwater cut","Weak\npreferences","Strong\npreferences"],fontsize=7.5)
    axes[1].set_ylim(-.03,1.03); axes[1].set_ylabel("Agreement rate")
    axes[1].set_title("(b) Sensitivity",fontsize=9)
    axes[1].legend(fontsize=6.8,frameon=False,loc="lower left")
    axes[1].grid(alpha=.25)
    fig.tight_layout()
    save(fig,"fig4_ablation_sensitivity")

    # LaTeX tables.
    def f(v,p=2): return f"{v:.{p}f}"
    lines=[]
    for n,s in zip(names,short):
        r=m.loc[n]
        ag="--" if n=="Independent farmers" else f(100*r.agreement,1)
        tm="--" if n=="Independent farmers" else f(r.seconds,2)
        label="Diffusion" if n=="Diffusion (proposed)" else n
        lines.append(f"{label} & {ag} & {f(r.objective,0)} & {f(100*r.water_saving,1)} & "
                     f"{f(r.pest,2)} & {f(100*r.infection,1)} & {f(r.food,1)} & {f(r.subsidy,1)} & {tm} " + chr(92)*2)
    (ROOT/"paper"/"table_main.tex").write_text(chr(10).join(lines)+chr(10))

    lines=[]
    for n,l in zip(ab,labels):
        r=m.loc[n]
        lines.append(f"{l} & {f(100*r.agreement,1)} & {f(r.objective,0)} & {f(100*r.water_saving,1)} & "
                     f"{f(100*r.infection,1)} & {f(r.subsidy,1)} & {f(r.welfare_change,1)} " + chr(92)*2)
    (ROOT/"paper"/"table_ablation.tex").write_text(chr(10).join(lines)+chr(10))

    import re
    maintex=ROOT/"paper"/"main.tex"
    tex=maintex.read_text()
    for n in ["table_main","table_ablation"]:
        content=(ROOT/"paper"/(n+".tex")).read_text().strip()
        pattern="% BEGIN "+n+chr(10)+".*?"+chr(10)+"% END "+n
        tex=re.sub(pattern,lambda m: "% BEGIN "+n+chr(10)+content+chr(10)+"% END "+n,tex,flags=re.S)
    maintex.write_text(tex)

    info=dict(example_instance=ex["instance"],example_area=int(ex["area"]),example_year=int(ex["year"]))
    (OUT/"figure_info.json").write_text(json.dumps(info,indent=2))

if __name__=="__main__":
    main()
