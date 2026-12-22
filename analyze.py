"""Regenerate paired comparisons, diagnostics and figures from locked scores."""
from pathlib import Path
import ast
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

METHODS=['uniform','early','late','dora']
NAMES=['Uniform','Early-heavy','Late-heavy','DoRA']
COLORS=['#176996','#bb4e17','#108269','#77449d']
SEEDS=[42,123,2026]
PAIRS=[('early','uniform'),('late','uniform'),('dora','uniform'),
       ('early','dora'),('late','dora'),('late','early')]


def save(fig,root,name):
    for fmt in ('png','pdf'):
        fig.savefig(root/f'{name}.{fmt}',dpi=350,bbox_inches='tight')
    plt.close(fig)


def examples(root,df):
    all_rows=[]
    reference=None
    for b in (8,16):
        for s in SEEDS:
            for m in METHODS:
                p=pd.read_csv(root/f'{m}-{b}-{s}'/'predictions.csv',keep_default_na=False)
                base=p[['idx','sentence','label']] if 'sentence' in p else p[['idx','label','negation','contrast']]
                if reference is None: reference=base
                assert base.equals(reference) and len(base)==872 and base.idx.is_unique
                r=df.query('method==@m and seed==@s and budget==@b').iloc[0]
                assert np.isclose((p.label==p.pred).mean(),r.accuracy)
                assert np.isclose(f1_score(p.label,p.pred),r.f1)
                if m=='uniform': out=base.copy()
                out[m]=p.pred
                out[m+'_prob']=p.positive
            out['disagree']=out[METHODS].nunique(axis=1)>1
            if 'sentence' in out:
                out['negation']=out.sentence.str.contains(r"\b(?:not|never|no|neither|nor|nothing|without|hardly|barely)\b|n\s*['’]t\b",case=False)
                out['contrast']=out.sentence.str.contains(r'\b(?:but|yet|although|though|however|despite|while|whereas|even if)\b',case=False)
            all_rows.append(out.assign(seed=s,budget=b))
    x=pd.concat(all_rows,ignore_index=True)
    x.to_csv(root/'examples.csv',index=False)
    x[x.disagree].to_csv(root/'disagreements.csv',index=False)
    slices=[]
    for name,g in [('all',x),('negation',x[x.negation]),('contrast',x[x.contrast])]:
        for (b,s),a in g.groupby(['budget','seed']):
            for m in METHODS:
                slices.append(dict(slice=name,budget=b,seed=s,method=m,n=len(a),
                                   errors=(a[m]!=a.label).sum(),accuracy=(a[m]==a.label).mean(),
                                   false_positive=((a[m]==1)&(a.label==0)).sum(),
                                   false_negative=((a[m]==0)&(a.label==1)).sum()))
    pd.DataFrame(slices).to_csv(root/'slices.csv',index=False)
    return x


def report(root):
    df=pd.read_csv(root/'metrics.csv')
    assert len(df)==24 and set(zip(df.method,df.budget,df.seed))=={
        (m,b,s) for m in METHODS for b in (8,16) for s in SEEDS}
    assert (df.adapter==df.budget*36864).all() and (df.total==df.adapter+592130).all()
    assert df.groupby('seed')[['head','order']].nunique().eq(1).all().all()
    x=examples(root,df)
    # Compare each decision against the corresponding uniform prediction.
    changes = []
    for (b, seed), group in x.groupby(['budget','seed']):
        baseline = group.uniform.eq(group.label)
        for method in METHODS[1:]:
            correct = group[method].eq(group.label)
            fixed = int((correct & ~baseline).sum())
            lost = int((~correct & baseline).sum())
            changes.append(dict(budget=b,seed=seed,method=method,
                                corrections=fixed,regressions=lost,net=fixed-lost))
    pd.DataFrame(changes).to_csv(root/'decision_changes.csv',index=False)
    keys=['accuracy','f1','seconds','peak_GiB','examples_per_second']
    summary=df.groupby(['budget','method','adapter','total'])[keys].agg(['mean','std'])
    summary.columns=['_'.join(k) for k in summary.columns]
    summary.to_csv(root/'summary.csv')
    comparisons=[]
    for (b,s),g in df.groupby(['budget','seed']):
        v=g.set_index('method')
        for a,c in PAIRS:
            delta=(v.loc[a,keys]-v.loc[c,keys]).astype(float)
            comparisons.append(dict(budget=b,seed=s,comparison=a+' - '+c,
                accuracy_pp=delta.accuracy*100,f1_pp=delta.f1*100,seconds=delta.seconds,GiB=delta.peak_GiB))
    paired=pd.DataFrame(comparisons)
    paired.to_csv(root/'paired_pp.csv',index=False)
    table=paired.groupby(['budget','comparison']).accuracy_pp.agg(['mean','std','min','max'])
    table['wins']=paired.assign(win=paired.accuracy_pp>0).groupby(['budget','comparison']).win.sum()
    table.to_csv(root/'paired_summary.csv')
    wide=df.set_index(['method','seed','budget'])[keys].unstack()
    gains=wide.xs(16,level=1,axis=1)-wide.xs(8,level=1,axis=1)
    gains.to_csv(root/'budget_changes.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#758594','axes.titleweight':'bold','pdf.fonttype':42})
    for key,title,factor in [('accuracy','Development accuracy (%)',100),('f1','Positive-class F1 (%)',100),
                             ('seconds','Training time (minutes)',1/60),('peak_GiB','Peak allocated GPU memory (GiB)',1)]:
        fig,axes=plt.subplots(1,4,figsize=(10.2,3.9),sharey=True,layout='constrained')
        for i,(m,ax) in enumerate(zip(METHODS,axes)):
            g=df[df.method==m]
            z=g.groupby('total')[key]
            ax.set_title(NAMES[i],color=COLORS[i])
            ax.errorbar([0,1],z.mean()*factor,yerr=z.std()*factor,color=COLORS[i],
                        capsize=4,lw=1.8,alpha=.9)
            for j,s in enumerate(SEEDS):
                y=g[g.seed==s].sort_values('total')[key]*factor
                ax.scatter(np.arange(2)+[-.16,-.055,.14][j],y,marker=['o','^','s'][j],s=29,
                           color=COLORS[i],edgecolor='white',linewidth=.5,zorder=5)
            ax.set(xticks=[0,1],xticklabels=[f'{n:,}' for n in sorted(df.total.unique())],xlim=(-.4,1.4))
            ax.grid(axis='y',alpha=.22)
        axes[0].set_ylabel(title)
        fig.supxlabel('Trainable parameters including the head',fontsize=10)
        handles=[plt.Line2D([],[],marker=mark,color='#344457',ls='',label=str(s))
                 for mark,s in zip('o^s',SEEDS)]
        handles.append(plt.Line2D([],[],color='#344457',label='Mean ± sample SD'))
        fig.legend(handles=handles,loc='outside upper center',ncol=4,frameon=False)
        save(fig,root,key)
    for key,ylabel in [('loss','Training loss · 50-step mean'),('eval_accuracy','Tuning accuracy (%)'),
                       ('eval_loss','Tuning loss'),('ranks','Rank per projection')]:
        fig,axes=plt.subplots(1,2,figsize=(9,3.9),layout='constrained',sharey=True)
        for ax,b in zip(axes,(8,16)):
            for m,name,color in zip(METHODS,NAMES,COLORS):
                if key=='ranks':
                    ranks=ast.literal_eval(df[(df.method==m)&(df.budget==b)].iloc[0].ranks)
                    ax.plot(range(1,13),ranks,'.-',color=color,label=name)
                    ax.set_xticks([1,3,6,7,10,12])
                    continue
                curves=[]
                for s in SEEDS:
                    h=pd.read_csv(root/f'{m}-{b}-{s}'/'history.csv')
                    assert h.step.tolist()==list(range(1,5686)) and h.eval_accuracy.count()==3
                    if key=='loss':
                        v=h.groupby((h.step-1)//50).agg({'step':'max','loss':'mean'}).set_index('step').loss
                    else:
                        v=h.set_index('epoch')[key].dropna()*(100 if key=='eval_accuracy' else 1)
                        ax.set_xticks([1,2,3])
                    curves.append(v)
                data=pd.concat(curves,axis=1)
                avg,sd=data.mean(axis=1),data.std(axis=1)
                ax.plot(avg.index,avg,color=color,label=name,marker=None if key=='loss' else 'o')
                ax.fill_between(avg.index,avg-sd,avg+sd,color=color,alpha=.11)
            ax.set_title(f'{b*36864:,} adapter weights')
            ax.grid(axis='y',alpha=.2)
            ax.set_xlabel(dict(loss='Optimizer step',ranks='Encoder layer').get(key,'Epoch'))
        axes[0].set_ylabel(ylabel)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
        save(fig,root,key)
    fig,axes=plt.subplots(1,2,figsize=(9,4.1),sharex=True,sharey=True,layout='constrained')
    for b,ax in zip((8,16),axes):
        a=paired[paired.budget==b]
        ax.axvline(0,color='#888888',lw=1)
        for i,s in enumerate(SEEDS):
            v=a[a.seed==s]
            ax.scatter(v.accuracy_pp,np.arange(6)+(i-1)*.15,color=COLORS[i],label=str(s))
        ax.set_yticks(range(6),v.comparison)
        ax.set_title(f'{b*36864:,} adapter weights')
        ax.set_xlabel('Accuracy difference (pp)')
        ax.grid(axis='y',alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    save(fig,root,'paired')
    with (root/'tables.md').open('w',encoding='utf8') as f:
        for name,data in [('Measured outcomes',summary),('Seed differences (pp)',table),('Higher minus lower budget',gains)]:
            print('## '+name,data.reset_index().to_markdown(index=False,floatfmt='.5f'),sep='\n\n',end='\n\n',file=f)


if __name__=='__main__':
    report(Path('results/full'))


