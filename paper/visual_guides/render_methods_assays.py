#!/usr/bin/env python3
"""Render four conceptual Methods guides as editable vector PDFs and PNG previews.

These figures describe algorithms, not additional experimental observations.
The signed weight maps and pairing table are explicitly illustrative. Boundary
masks and utility curves are calculated from the equations in the manuscript.
No source data, saved checkpoints, or scientific-package files are modified.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "vision_research_visual_guides_mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (Path(__file__).resolve().parents[1] / "revision_figures"
                  if Path(__file__).resolve().parent.name == "visual_guides"
                  else ROOT / "paper/revision_figures")
BLUE, ORANGE, GREEN, VIOLET = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
DARK, GRAY, LIGHT, PALE = "#233247", "#64748B", "#D8DEE7", "#F3F6F9"
W = 7.1
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "text.color": DARK, "axes.labelcolor": DARK, "axes.edgecolor": GRAY,
    "xtick.color": GRAY, "ytick.color": GRAY,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans", "axes.linewidth": .7,
})


def blend(color, strength):
    return tuple(1 - strength * (1-v) for v in to_rgb(color))


def canvas(height):
    fig = plt.figure(figsize=(W, height), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, W), ylim=(0, height), aspect="equal")
    ax.axis("off")
    return fig, ax


def text(ax, x, y, s, size=10.5, ha="center", va="center", color=DARK,
         weight="normal", **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color,
                   fontweight=weight, linespacing=1.25, **kw)


def heading(ax, x, y, letter, title, size=11):
    text(ax, x, y, letter, size=12, ha="left", weight="bold")
    text(ax, x+.23, y, title, size=size, ha="left", weight="bold")


def box(ax, x, y, w, h, label=None, color=BLUE, fill=.06, size=10.5):
    p = FancyBboxPatch((x,y), w,h, boxstyle="round,pad=0.018,rounding_size=0.055",
                       facecolor=blend(color,fill), edgecolor=blend(color,.55), lw=.8)
    ax.add_patch(p)
    if label:
        text(ax,x+w/2,y+h/2,label,size=size)
    return p


def arrow(ax, a, b, color=GRAY, width=1.0, style="-|>", scale=10):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=scale,
                                linewidth=width,color=color,shrinkA=0,shrinkB=0))


def signed_map(ax, x, y, size, gain=1):
    # A designed sign pattern, not weights from any experimental model.
    vals=np.array([[-.5,-.3,-.5],[-.3,1.,-.3],[-.5,-.3,-.5]])
    for r in range(3):
        for c in range(3):
            value=vals[r,c]
            color=BLUE if value>0 else ORANGE
            ax.add_patch(Rectangle((x+c*size/3,y+(2-r)*size/3),size/3,size/3,
                                   facecolor=blend(color,min(.88,abs(value)*gain)),
                                   edgecolor="white",lw=.7))
            text(ax,x+(c+.5)*size/3,y+(2.5-r)*size/3,"+" if value>0 else "−",
                 size=10,color=DARK)
    ax.add_patch(Rectangle((x,y),size,size,facecolor="none",edgecolor=LIGHT,lw=.7))


def stimulus(ax,x,y,size,surround,target=GRAY,mode="both"):
    ax.add_patch(Rectangle((x,y),size,size,facecolor=surround,edgecolor=GRAY,lw=.6))
    if mode != "uniform":
        ax.add_patch(Rectangle((x+size/3,y+size/3),size/3,size/3,
                               facecolor=target,edgecolor="white",lw=.6))


def region_icon(ax,x,y,size,which):
    stimulus(ax,x,y,size,blend(GREEN,.55) if which=="ring" else PALE,
             target=blend(BLUE,.75) if which=="target" else "white")


def finish(fig, name, out):
    fig.savefig(out/f"{name}.pdf", facecolor="white", metadata={
        "Title": name.replace("_"," "),
        "Creator": "render_methods_assays.py", "CreationDate": None,
        "ModDate": None,
        "Subject": "Conceptual Methods guide; illustrative graphics are not experimental data",
    })
    fig.savefig(out/f"{name}.png", dpi=220, facecolor="white")
    plt.close(fig)


def opponency(out):
    fig,ax=canvas(3.9)
    for x in (2.37,4.73):
        ax.plot([x,x],[.33,3.68],color=LIGHT,lw=.7)
    heading(ax,.13,3.65,"A","Amplitude-based count",size=10.5)
    heading(ax,2.49,3.65,"B","Normalized score",size=10.5)
    heading(ax,4.86,3.65,"C","Uniform cone signs",size=10.5)

    signed_map(ax,.83,2.62,.70,gain=.9)
    text(ax,1.18,2.39,"Illustrative signed weights",size=10)
    arrow(ax,(1.18,2.21),(1.18,2.02))
    box(ax,.22,1.31,1.91,.64,"Chromatic amplitude\n× spatial sign balance",BLUE)
    arrow(ax,(1.18,1.24),(1.18,1.06))
    text(ax,1.18,.88,"Initialization threshold",size=10)
    text(ax,1.18,.49,"Count among 8 filters",size=11,weight="bold")

    signed_map(ax,2.77,2.72,.52,gain=.45)
    signed_map(ax,3.91,2.72,.52,gain=1.35)
    arrow(ax,(3.43,2.99),(3.76,2.99),color=VIOLET)
    text(ax,3.60,3.20,"×3",size=10,color=VIOLET)
    text(ax,3.60,2.39,"Same pattern, changed gain",size=10)
    box(ax,2.58,1.31,2.03,.72,color=VIOLET)
    text(ax,3.60,1.83,r"$D=CA\times\mathrm{balance}$",size=13)
    text(ax,3.60,1.51,"C: chromatic fraction\nA: axis coherence",size=10)
    text(ax,3.60,.91,"Invariant to uniform gain",size=10,color=VIOLET)
    text(ax,3.60,.49,"Continuous D +\nthresholded fraction",size=11,weight="bold")

    for x,label,color in [(4.97,"±L",ORANGE),(5.64,"±M",GREEN),(6.31,"±S",BLUE)]:
        box(ax,x,2.77,.55,.47,label,color,fill=.15,size=11)
    text(ax,5.91,2.42,"Uniform field modulations",size=10)
    arrow(ax,(5.91,2.23),(5.91,2.04))
    box(ax,4.96,1.31,1.91,.66,color=GREEN)
    text(ax,5.91,1.75,r"$R_j=\frac{r_j^{+}-r_j^{-}}{2}$",size=13)
    text(ax,5.91,1.45,"Convolution, before ReLU",size=10)
    text(ax,5.91,.93,r"$R_S(R_L+R_M)<0$",size=13)
    text(ax,5.91,.49,"Count opposite\nS vs L+M signs",size=11,weight="bold")
    text(ax,W/2,.19,"Distinct measurements; illustrative maps do not identify physiological cell classes.",size=10,color=GRAY)
    finish(fig,"methods_opponency",out)


def induction(out):
    fig,ax=canvas(4.2)
    ax.plot([3.56,3.56],[.22,3.92],color=LIGHT,lw=.7)
    ax.plot([.17,6.94],[2.34,2.34],color=LIGHT,lw=.7)
    heading(ax,.15,3.96,"A","Fixed target, changing surround")
    stimulus(ax,.55,2.88,.64,blend(ORANGE,.60),target="#A6ADB5")
    stimulus(ax,2.31,2.88,.64,blend(BLUE,.60),target="#A6ADB5")
    text(ax,.87,3.69,"− surround",size=10)
    text(ax,2.63,3.69,"+ surround",size=10)
    ax.plot([.87,.87,2.63,2.63],[2.77,2.65,2.65,2.77],color=GRAY,lw=.8)
    text(ax,1.75,2.49,"Same target LMS; measure response Δ",size=10)

    heading(ax,3.76,3.96,"B","Calibrate independently")
    for y,label,mode in [(3.15,"Local a: uniform field","uniform"),
                         (2.57,"Pooled a: target only","both")]:
        if mode=="uniform":
            stimulus(ax,3.91,y,.36,blend(ORANGE,.60),mode="uniform")
            stimulus(ax,4.39,y,.36,blend(BLUE,.60),mode="uniform")
        else:
            stimulus(ax,3.91,y,.36,"#DDE2E8",target=blend(ORANGE,.85))
            stimulus(ax,4.39,y,.36,"#DDE2E8",target=blend(BLUE,.85))
        text(ax,4.09,y+.18,"−",size=11)
        text(ax,4.57,y+.18,"+",size=11)
        arrow(ax,(4.91,y+.18),(5.22,y+.18))
        text(ax,5.36,y+.18,label.replace(": ","\n"),size=10.5,ha="left")

    heading(ax,.15,2.13,"C","Signed calibrated response")
    text(ax,1.78,1.65,r"$I=\frac{\Delta^{\mathsf{T}}a}{a^{\mathsf{T}}a}$",size=19)
    arrow(ax,(1.75,1.03),(.47,1.03),color=ORANGE)
    arrow(ax,(1.75,1.03),(3.08,1.03),color=BLUE)
    ax.plot([1.75,1.75],[.96,1.10],color=DARK,lw=1.0)
    text(ax,.81,.78,"I < 0: contrast",size=10,color=ORANGE)
    text(ax,2.63,.78,"I > 0: assimilation",size=10,color=BLUE)
    text(ax,1.78,.36,"Vanishing calibration → undefined",size=10)

    heading(ax,3.76,2.13,"D","Antagonistic readout")
    region_icon(ax,4.10,1.18,.58,"target")
    region_icon(ax,5.98,1.18,.58,"ring")
    text(ax,5.32,1.47,r"$-\,b\,\times$",size=19)
    text(ax,4.39,.97,"Target mean",size=10,color=BLUE)
    text(ax,6.27,.97,"Surround mean",size=10,color=GREEN)
    text(ax,5.35,.49,"Subtraction supplied by readout;\ncoefficient and features learned.",size=10.5)
    finish(fig,"methods_induction",out)


def access_mask(ax,cx,cy,t,d,cell=.115):
    side=t*cell
    mask=np.ones((t,t),dtype=bool)
    if t>2*d:
        mask[d:-d,d:-d]=False
    for r in range(t):
        for c in range(t):
            ax.add_patch(Rectangle((cx-side/2+c*cell,cy-side/2+r*cell),cell,cell,
                                   facecolor=blend(GREEN,.68) if mask[r,c] else "#E4E8EE",
                                   edgecolor="white",lw=.45))
    ax.add_patch(Rectangle((cx-side/2,cy-side/2),side,side,
                           facecolor="none",edgecolor=GRAY,lw=.7))
    return float(mask.mean())


def comparisons(out):
    fig,ax=canvas(4.2)
    heading(ax,.17,3.90,"A","Spatial access at fixed weights")
    for x,col,label in [(4.58,blend(GREEN,.68),"Accessible"),(5.95,"#E4E8EE","Interior")]:
        ax.add_patch(Rectangle((x,3.84),.12,.12,facecolor=col,edgecolor=LIGHT,lw=.5))
        text(ax,x+.18,3.90,label,size=10,ha="left")
    for cx,t,d in [(.80,3,1),(2.40,5,1),(4.20,9,1),(6.10,9,3)]:
        text(ax,cx,3.64,f"t = {t}, d = {d}",size=10)
        f=access_mask(ax,cx,3.00,t,d)
        text(ax,cx,2.34,f"{f:.1%} accessible",size=10)
    text(ax,W/2,2.08,r"$f(t,d)=1-\max(t-2d,0)^2/t^2$",size=12)
    ax.plot([.17,6.94],[1.91,1.91],color=LIGHT,lw=.7)
    ax.plot([3.56,3.56],[.16,1.78],color=LIGHT,lw=.7)
    heading(ax,.15,1.72,"B","Emphasize a BY locus")
    p=fig.add_axes([.44/W,.78/4.2,2.64/W,.67/4.2])
    xs=np.linspace(-.38,.38,601)
    for mu,col in [(-.2,BLUE),(0,GREEN),(.2,ORANGE)]:
        p.plot(xs,.02+np.exp(-(xs-mu)**2/(2*.1**2)),color=col,lw=1.7)
    p.set(xlim=(-.38,.38),ylim=(0,1.08),xticks=[-.2,0,.2],yticks=[])
    p.set_xticklabels(["−0.2","0","+0.2"],fontsize=10)
    p.set_ylabel("w",fontsize=11,rotation=0,labelpad=8)
    p.spines[["top","right","left"]].set_visible(False)
    p.tick_params(axis="x",length=3,pad=2)
    text(ax,1.78,.43,r"Frequency or loss: expected $w\ell$",size=10)
    text(ax,1.78,.20,r"Both: expected $w^2\ell$",size=10)

    heading(ax,3.76,1.72,"C","Compare distinct levels")
    for y,first,second,col in [(1.32,"Six LMS means","Held-out decoding",BLUE),
                               (.84,"Filter axes","Coordinate convention",VIOLET),
                               (.46,"Eight source scenes","Spatial correlations",GREEN)]:
        ax.add_patch(Rectangle((3.87,y-.07),.12,.12,facecolor=col,edgecolor="none"))
        text(ax,4.12,y+.04,first,size=10.5,ha="left")
        text(ax,4.12,y-.16,"→ "+second,size=10,ha="left",color=GRAY)
    finish(fig,"methods_comparisons",out)


def inference(out):
    fig,ax=canvas(4.2)
    ax.plot([3.56,3.56],[2.35,3.95],color=LIGHT,lw=.7)
    heading(ax,.17,3.90,"A","Seed is the replicate")
    for x,label in [(.65,"Seed"),(1.55,"Cond. A"),(2.45,"Cond. B")]:
        text(ax,x,3.60,label,size=10,weight="bold")
    for i,y in enumerate((3.30,3.01,2.72)):
        if i==1:
            ax.add_patch(Rectangle((.30,y-.12),2.53,.24,facecolor=PALE,edgecolor="none"))
        text(ax,.65,y,("i","j","k")[i],size=10.5)
        for j,x in enumerate((1.55,2.45)):
            if i==1 and j==1:
                text(ax,x,y,"undefined",size=10,color=GRAY)
            else:
                ax.plot(x,y,"o",color=BLUE if j==0 else GREEN,markersize=6)
        if i != 1:
            ax.plot([1.65,2.34],[y,y],color=LIGHT,lw=1.2)
    text(ax,1.77,2.43,"Contrasts use common finite seeds",size=10)
    heading(ax,3.76,3.90,"B","Keep cohorts separate")
    box(ax,3.89,3.10,2.91,.58,"Size comparison: 20 paired seeds\n60–79 per core condition",BLUE,size=10.5)
    box(ax,3.89,2.37,2.91,.58,"Mechanistic/control: 30 seeds\n0–29 per core condition",GREEN,size=10.5)

    heading(ax,.15,2.11,"C","Infer within complete contrast families")
    box(ax,.21,1.35,1.69,.54,"Paired seed\ncontrasts",BLUE)
    box(ax,2.19,1.35,2.18,.54,"Seed bootstrap +\nsign-based test",VIOLET)
    box(ax,4.66,1.35,2.19,.54,"Multiplicity correction\nfor the full family",GREEN)
    arrow(ax,(1.95,1.62),(2.12,1.62))
    arrow(ax,(4.42,1.62),(4.59,1.62))
    text(ax,W/2,1.20,"Planned Holm analyses and exploratory sign-flip/BH analyses remain distinct.",size=10,color=GRAY)

    heading(ax,.15,.98,"D","Trace each figure to its evidence")
    steps=[(.21,1.35,"Source spectra",BLUE),(1.84,1.65,"Settings + weights",VIOLET),
           (3.77,1.31,"Seed records",GREEN),(5.37,1.48,"Tables + figures",ORANGE)]
    for x,w,label,col in steps:
        box(ax,x,.42,w,.39,label,col,size=10)
    for left,right in zip(steps[:-1],steps[1:]):
        arrow(ax,(left[0]+left[1]+.06,.615),(right[0]-.07,.615))
    text(ax,W/2,.19,"Audit: complete saved-evidence reanalysis; representative retraining.",size=10,color=GRAY)
    finish(fig,"methods_inference",out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for render in (opponency,induction,comparisons,inference):
        render(args.output)
    print(f"Rendered four conceptual Methods guides in {args.output}")


if __name__=="__main__":
    main()
