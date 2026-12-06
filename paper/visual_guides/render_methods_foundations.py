#!/usr/bin/env python3
"""Draw introductory Methods schematics; no model training or result estimation.

The spectrum is a retained example, or read directly from a prepared training bank. Spectral
functions are imported from the unchanged scientific release. Geometry masks
and parameter counts are checked against the implemented model.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'vr-visual-guides'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODE = next((p for p in (ROOT/'reproducibility/code', ROOT/'code', HERE.parents[1]/'code')
             if (p/'revision/spectral.py').exists()), None)
if CODE is None:
    raise SystemExit('Run within the Vision Research workspace or published repository.')
sys.path.insert(0, str(CODE))
from revision.spectral import WAVELENGTHS, CONES, planck_illuminant, reflectance_to_lms
from revision.models import Geometry, RevisionCNN

INK='#233247'; GRAY='#64748B'; BLUE='#0072B2'; ORANGE='#D55E00'
GREEN='#009E73'; PURPLE='#CC79A7'; LIGHT='#F1F5F9'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,
                     'axes.titlesize':11,'axes.labelsize':10,'xtick.labelsize':9,
                     'ytick.labelsize':9,'pdf.fonttype':42,'ps.fonttype':42,
                     'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':GRAY,
                     'axes.spines.top':False,'axes.spines.right':False})

def canvas(height):
    f=plt.figure(figsize=(7.1,height),facecolor='white')
    a=f.add_axes([0,0,1,1]); a.set(xlim=(0,1),ylim=(0,1)); a.axis('off')
    return f,a

def txt(ax,x,y,s,size=10.5,**kw):
    return ax.text(x,y,s,fontsize=size,va='center',**kw)

def arrow(ax,x1,y1,x2,y2,color=GRAY):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',
                               mutation_scale=11,lw=1.25,color=color))

def box(ax,x,y,w,h,label,color=BLUE,size=10.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.012',
                 fc=LIGHT,ec=color,lw=1.2))
    txt(ax,x+w/2,y+h/2,label,size,ha='center')

def save(fig,out,name):
    for ext in ('pdf','png'):
        fig.savefig(out/f'{name}.{ext}',dpi=200,facecolor='white',
                    metadata={'Creator':'Vision Research reproducible visual guides'} if ext=='pdf' else None)
    plt.close(fig)

def spectral(out,example):
    r=np.asarray(example['reflectance'],float)
    assert r.shape==(31,) and np.allclose(CONES.sum(1),1)
    fig,base=canvas(3.9)
    txt(base,.035,.955,'A  Surface spectrum',12,weight='bold')
    txt(base,.365,.955,'B  Shared illumination',12,weight='bold')
    txt(base,.695,.955,'C  Cone sampling',12,weight='bold')
    a=fig.add_axes([.085,.50,.235,.33]); a.plot(WAVELENGTHS,r,color=GREEN,lw=2)
    a.set(xlim=(400,700),ylim=(0,max(.3,float(r.max())*1.15)),xticks=[400,550,700],
          xlabel='Wavelength (nm)',ylabel='Reflectance')
    a=fig.add_axes([.415,.50,.235,.33])
    for t,c,ls in [(3000,ORANGE,'-'),(6500,GRAY,'--'),(25000,BLUE,':')]:
        a.plot(WAVELENGTHS,planck_illuminant(t),color=c,ls=ls,lw=1.8,label=f'{t:,} K')
    a.set(xlim=(400,700),ylim=(0,1.18),xticks=[400,550,700],xlabel='Wavelength (nm)',ylabel='Relative power')
    a.legend(fontsize=8.3,frameon=False,loc='lower right',handlelength=1.4)
    a=fig.add_axes([.745,.50,.225,.33])
    for values,label,c in zip(CONES,['L','M','S'],[ORANGE,GREEN,BLUE]):
        a.plot(WAVELENGTHS,values,color=c,lw=2,label=label)
    a.set(xlim=(400,700),ylim=(0,.145),xticks=[400,550,700],yticks=[0,.05,.10],
          xlabel='Wavelength (nm)',ylabel='Sensitivity')
    a.legend(ncol=3,fontsize=8.5,frameon=False,handlelength=.8,columnspacing=.7,loc='upper center')
    txt(base,.17,.38,'One prepared example',9.5,ha='center',color=GRAY)
    txt(base,.53,.38,'Target and surround share T',9.5,ha='center',color=GRAY)
    txt(base,.85,.38,'Approximate Gaussian cones',9.5,ha='center',color=GRAY)
    box(base,.035,.17,.35,.14,r'$r(\lambda)\, i_T(\lambda)$'+'  →  radiance',GREEN,12)
    arrow(base,.393,.24,.44,.24)
    box(base,.45,.17,.22,.14,'Cone-weighted sum\n→ L, M, S',BLUE)
    arrow(base,.68,.24,.72,.24)
    box(base,.73,.17,.23,.14,'Three input channels\n→ spatial patch',BLUE)
    txt(base,.035,.067,'Analysis coordinates:',10.5,weight='bold')
    txt(base,.29,.067,r'$L+M$     $L-M$     $S-(L+M)/2$',11)
    txt(base,.965,.067,'Network input is LMS',9.5,ha='right',color=GRAY)
    save(fig,out,'methods_spectral')
    return {'sample_lms_6500K':reflectance_to_lms(r,planck_illuminant(6500)).tolist(),
            'cone_sums':CONES.sum(1).tolist(),'prepared_example':example['provenance']}

def geometry(out):
    fig,base=canvas(3.9)
    fractions=[]
    for k,(p,t) in enumerate([(9,3),(15,5),(27,9)]):
        cx=.17+k*.33
        txt(base,cx,.95,f'{chr(65+k)}  {p} × {p} patch',12,weight='bold',ha='center')
        ax=fig.add_axes([cx-.105,.52,.21,.37]); ax.set_aspect('equal')
        ax.set(xlim=(0,p),ylim=(0,p)); ax.axis('off')
        g=Geometry(p,t); start=(p-t)//2
        ax.add_patch(Rectangle((0,0),p,p,fc='#E2E8F0',ec=GRAY,lw=1))
        ax.add_patch(Rectangle((start,start),t,t,fc='#C5E8DF',ec=GREEN,lw=1.5))
        for x in range(p+1):
            ax.plot([x,x],[0,p],color='white',lw=.4)
            ax.plot([0,p],[x,x],color='white',lw=.4)
        ax.add_patch(Rectangle((start,start),t,t,fill=False,ec=GREEN,lw=1.5))
        assert g.ring().sum()==p*p-t*t
        txt(base,cx,.45,f'{t} × {t} target',11,ha='center',color=GREEN)
        fractions.append(1-max(t-2,0)**2/t**2)
    txt(base,.5,.365,'Target side = 1/3 of patch side  •  Target area = 1/9 of patch area',10.5,ha='center')
    base.plot([.035,.965],[.32,.32],color='#CBD5E1',lw=.8)
    txt(base,.035,.26,'D  Nine spatial taps; different spacing',11,weight='bold')
    for x,d in [(.11,1),(.32,3)]:
        ax=fig.add_axes([x-.057,.035,.114,.15]); ax.set(xlim=(-.5,6.5),ylim=(-.5,6.5),aspect='equal'); ax.axis('off')
        for i in range(7):
            for j in range(7):
                ax.add_patch(Rectangle((i-.45,j-.45),.9,.9,fc=LIGHT,ec='white'))
        for i in [-d,0,d]:
            for j in [-d,0,d]:
                ax.add_patch(Rectangle((3+i-.45,3+j-.45),.9,.9,fc=BLUE if d==1 else PURPLE))
        txt(base,x,.205,f'Dilation {d}',10,ha='center')
    txt(base,.47,.19,'d = 1: adjacent samples',10.5)
    txt(base,.47,.12,'d = 3: sparse 7 × 7 footprint',10.5)
    txt(base,.47,.05,'Diagrams show geometry, not display colors.',9.5,color=GRAY)
    save(fig,out,'methods_geometry')
    assert np.allclose(fractions,[8/9,16/25,32/81])
    return {'patch_target_pairs':[[9,3],[15,5],[27,9]],'dilation1_boundary_fractions':fractions,
            'dilation3_t9_fraction':1-(9-6)**2/9**2,'sparse_taps':9}

def stack(ax,x,y,w,h,n,color):
    for i in reversed(range(n)):
        ax.add_patch(Rectangle((x+i*.009,y+i*.010),w,h,fc='white' if i else LIGHT,ec=color,lw=.9))

def network(out):
    fig,base=canvas(4.15)
    txt(base,.035,.955,'A  Local feature maps',12,weight='bold')
    stack(base,.055,.705,.105,.15,3,BLUE)
    txt(base,.12,.66,'LMS input\n3 channels',10.5,ha='center')
    arrow(base,.20,.79,.30,.79)
    stack(base,.34,.705,.105,.15,4,ORANGE)
    txt(base,.41,.66,'3 × 3 convolution\n8 maps + ReLU',10.5,ha='center')
    arrow(base,.51,.79,.61,.79)
    stack(base,.65,.705,.105,.15,3,GREEN)
    txt(base,.72,.66,'1 × 1 convolution\n4 maps + ReLU',10.5,ha='center')
    txt(base,.96,.79,'Only the first\nconvolution mixes\nneighboring pixels.',9.8,ha='right')
    base.plot([.035,.965],[.585,.585],color='#CBD5E1',lw=.8)
    txt(base,.035,.54,'B  Global task readout',12,weight='bold')
    box(base,.045,.32,.22,.15,'Target mean: 4\nFull-patch mean: 4',GREEN,10)
    arrow(base,.28,.395,.34,.395)
    box(base,.355,.32,.16,.15,'Concatenate\n8 values',BLUE,10)
    arrow(base,.53,.395,.59,.395)
    box(base,.605,.32,.16,.15,'Dense head\n16 + ReLU',BLUE,10)
    arrow(base,.78,.395,.83,.395)
    txt(base,.91,.40,'Task\noutput',11,ha='center',weight='bold')
    txt(base,.035,.26,'C  Train separate models on paired data and body initialization',11,weight='bold')
    box(base,.045,.065,.42,.115,'Category: 2 logits → cross-entropy',BLUE,10.5)
    box(base,.525,.065,.43,.115,'Illuminant: 1 value → squared error',ORANGE,10.5)
    txt(base,.255,.025,'438 parameters',9.5,ha='center',color=GRAY)
    txt(base,.74,.025,'421 parameters',9.5,ha='center',color=GRAY)
    save(fig,out,'methods_network')
    counts={m:sum(p.numel() for p in RevisionCNN(objective=m).parameters()) for m in ['classify','regress']}
    assert counts=={'classify':438,'regress':421}
    return {'parameter_counts':counts,'pooling':'target mean plus full-patch mean; both 4-dimensional',
            'objectives':'separately trained models, not joint multitask training'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'paper/revision_figures')
    inputs=parser.add_mutually_exclusive_group()
    inputs.add_argument('--example',type=Path,help='An explicit explanatory spectrum JSON; defaults to the retained example.')
    inputs.add_argument('--prepared-data',type=Path,help='Prepared directory containing train_bank.npy, or its parent data directory. Read the example directly from this bank.')
    parser.add_argument('--sample-index',type=int,default=0,help='Training-bank row for --prepared-data (default: 0).')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    if args.prepared_data is not None:
        prepared=args.prepared_data.resolve()
        if not (prepared/'train_bank.npy').is_file():
            prepared=prepared/'prepared'
        bank_path=prepared/'train_bank.npy'
        bank=np.load(bank_path,mmap_mode='r',allow_pickle=False)
        if bank.ndim!=2 or bank.shape[1]!=31 or not 0<=args.sample_index<len(bank):
            parser.error('The prepared bank must have 31 columns and contain the requested nonnegative sample index.')
        reflectance=np.asarray(bank[args.sample_index],dtype=float)
        if not np.isfinite(reflectance).all():
            parser.error('The requested spectrum has non-finite values.')
        example={'reflectance':reflectance.tolist(),'provenance':{
            'source':str(bank_path),'index':args.sample_index,'array_shape':list(bank.shape),
            'sha256':hashlib.sha256(bank_path.read_bytes()).hexdigest(),
            'usage':'Single directly loaded prepared effective-reflectance example for an explanatory curve; no result or representative population claim.'}}
    else:
        if args.sample_index!=0:
            parser.error('--sample-index requires --prepared-data.')
        example_path=args.example or HERE/'visual_guide_sources/spectral_example.json'
        example=json.loads(example_path.read_text())
    (args.output/'spectral_example_used.json').write_text(json.dumps(example,indent=2)+'\n')
    checks={'spectral':spectral(args.output,example),'geometry':geometry(args.output),'network':network(args.output)}
    checks.update(status='passed',role='Methods illustrations; no fitted or simulated research outcomes',
                  code_sources={str(p.relative_to(CODE)):hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [CODE/'revision/spectral.py',CODE/'revision/models.py']})
    (args.output/'methods_foundations_validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Rendered 3 Methods guides; spectral, geometry and architecture checks passed.')

if __name__=='__main__': main()
