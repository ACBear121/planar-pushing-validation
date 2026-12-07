"""Generate the support-only mechanism figure from recorded unit-test outputs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def plot(folder):
    config=json.loads((folder/"unit_config.json").read_text())
    rows=read(folder/"unit_summary.csv")
    lookup={(r["case"],r["test"]):float(r["metric"]) for r in rows if r["direction_deg"] in ("0","0.0")}
    torque=lambda case:1000*lookup[case,"steady_spin"]
    mu=config["floor_mu"]
    ideal=mu*.8374*config["g_m_s2"]*config["analytic_uniform_friction_radius_m"]*1000
    data=[("Box",torque("box")),("3×3",torque("grid3")),
          ("5×5",torque("grid5")),("7×7",torque("grid"))]
    grid_idx=np.arange(len(data))
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
    ax=axes[0]
    ax.plot(grid_idx,[v for _,v in data],"o-",color="#115a72",label="Original pair stiffness",lw=2)
    ax.plot(grid_idx,[torque(s) for s in ["box","grid3_matched","grid5_matched","grid7_matched"]],
            "s--",color="#ba521e",ms=5,label="Matched vertical compliance",lw=1.5)
    ax.axhline(ideal,color="#888",ls=":",lw=1.5,label="Ideal uniform pressure")
    ax.set_xticks(grid_idx,[n for n,_ in data]);ax.set_ylabel("Steady resisting torque (mN·m)")
    ax.set_title("A   Rotational resistance",loc="left",weight="bold",fontsize=11)
    ax.legend(loc="upper right",fontsize=7.5,frameon=False)
    ax.set_ylim(35,157); ax.grid(axis="y",alpha=.18)
    ax=axes[1]
    pressure=np.zeros((7,7))
    loads=read(folder/"rotation_patch_loads.csv")
    for row in loads:
        if row["case"]=="grid":
            _,i,j=row["patch"].split("_");pressure[int(j),int(i)]=100*float(row["fraction_total_normal"])
    grid=ax.imshow(pressure,origin="lower",cmap="YlGnBu",vmin=0)
    ax.set_title("B   Load carried while spinning",loc="left",weight="bold",fontsize=11)
    ax.set_xlabel("Pad column");ax.set_ylabel("Pad row")
    ax.set_xticks([0,3,6], [1,4,7]);ax.set_yticks([0,3,6],[1,4,7])
    bar=fig.colorbar(grid,ax=ax,shrink=.76,aspect=20)
    bar.set_label("Normal-load share (%)",fontsize=8)
    ax=axes[2]
    ids=["box","box_noslip","grid","grid_noslip"]
    mm=[lookup[case,"creep"] for case in ids]
    ax.bar(np.arange(4),np.array(mm)*1000,color=["#115a72","#7ab4c3","#115a72","#7ab4c3"])
    ax.set_xticks(np.arange(4),["Box","Box +\nNoSlip","7×7","7×7 +\nNoSlip"],fontsize=8)
    ax.set_yscale("log");ax.set_ylabel("Displacement in 1 s (µm)")
    ax.set_title("C   Sub-threshold drift",loc="left",weight="bold",fontsize=11)
    ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
    for a in axes:
        a.spines[["top","right"]].set_visible(False)
    fig.savefig(folder/"mechanisms.png",dpi=200)
    fig.savefig(folder/"mechanisms.pdf")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).parent/"results"/"units")
    plot(parser.parse_args().out)
