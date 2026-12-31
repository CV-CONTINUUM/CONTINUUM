"""Redraw the README chart from the two within-scene pooled rows."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

root = Path(__file__).resolve().parents[1]
with (root/"results/test_precision.csv").open(encoding="utf-8",newline="") as f:
    data = [r for r in csv.DictReader(f) if r["mask"]=="pooled"]
mpl.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "continuum-04"})
fig = plt.figure(figsize=(10.6,3.65),facecolor="#f5f9fa")
ax = fig.add_axes([.174,.235,.69,.465],facecolor="none")
ink, slate = "#123448", "#425f70"
fig.text(.04,.84,"How much did the display rule improve precision?",color=ink,fontsize=18,weight="bold")
fig.text(.04,.745,"One-second interruptions   /   Y3   /   difference from the time-matched reference",color=slate,fontsize=11.4)
ax.set(xlim=(-.6,2),ylim=(-.48,1.48))
ax.set_yticks([1,0], [r["scene"] for r in data],fontsize=12,color=ink,weight="bold")
ax.set_xticks([-.5,0,.5,1,1.5,2])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f"{x:+g}" if x else "0"))
ax.tick_params(axis="both",length=0,pad=9)
ax.tick_params(axis="x",labelsize=10,colors=slate)
for s in ax.spines.values():
    s.set_visible(False)
ax.grid(axis="x",color="#d2e1e5",lw=.8)
ax.axvline(0,color=slate,lw=1.4)
for r,y,c in zip(data,[1,0],["#007365","#36539a"]):
    x,lo,hi = (float(r[k]) for k in ("delta_pp","lower_pp","upper_pp"))
    ax.plot([lo,hi],[y,y],lw=3,color=c,solid_capstyle="round")
    ax.plot([lo,hi],[y,y],ls="",marker="|",ms=14,mew=2,color=c)
    ax.scatter([x],[y],s=150,color=c,edgecolors="white",linewidths=1.6,zorder=3)
    ax.text(2.10,y,f"{x:+.2f} pp",fontsize=12,weight="bold",va="center",color=c)
fig.text(.04,.049,"Points show gains in percentage points. Lines show the saved block bootstrap intervals.",fontsize=10.6,color=slate)
fig.savefig(root/"docs/precision.svg",metadata={"Date":None,"Title":"Precision gain for two held-out scenes"})
# Keep Matplotlib's multi-line SVG paths clean in Git.
svg = root/"docs/precision.svg"
svg.write_text("\n".join(x.rstrip() for x in svg.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
