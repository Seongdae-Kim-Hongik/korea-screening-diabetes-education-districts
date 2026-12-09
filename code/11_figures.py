import importlib.util,os,math,unicodedata as u
import numpy as np,pandas as pd,geopandas as gpd,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
H0=os.path.dirname(os.path.abspath(__file__));s=importlib.util.spec_from_file_location('f',f'{H0}/10_facts.py');f=importlib.util.module_from_spec(s);s.loader.exec_module(f)
O=f'{H0}/../그림';plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
# Figure 1: trend (annual proportion with exact 95% interval). Not fitted values
from scipy.stats import beta
def cp(k,n):return beta.ppf(.025,k,n-k+1),beta.ppf(.975,k+1,n-k)
T=[];Z=f.Z.groupby('year')[['cases','offset','n_m','d_m','n_f','d_f']].sum()
fig,ax=plt.subplots(figsize=(7.2,4.3))
for a,b,l,c,m in(('cases','offset','Total','#222222','o'),('n_m','d_m','Men','#1f77b4','s'),('n_f','d_f','Women','#d1495b','^')):
    p=Z[a]/Z[b]*100;lo,hi=zip(*[cp(x,y) for x,y in zip(Z[a],Z[b])]);lo,hi=np.array(lo)*100,np.array(hi)*100
    ax.errorbar(Z.index,p,yerr=[p-lo,hi-p],color=c,marker=m,ms=5,lw=1.6,capsize=2.5,label=l);T+= [dict(year=y,group=l,cases=int(x),examinees=int(n),percent=q,lo=g,hi=h) for y,x,n,q,g,h in zip(Z.index,Z[a],Z[b],p,lo,hi)]
ax.set_xticks(Z.index);ax.tick_params(axis='x',rotation=45);ax.set_ylabel('Classified as treated for diabetes\n(% of first-stage examinees)');ax.set_xlabel('Year');ax.set_ylim(0);ax.legend(frameon=False,loc='upper left',ncol=3);fig.tight_layout();fig.savefig(f'{O}/Figure1.png',dpi=300);plt.close(fig)
pd.DataFrame(T).to_csv(f'{O}/Figure1_값.csv',index=False)
# Figure 2: map. Observed count / E_std by period (summed over fitted cells only)
g=gpd.read_file(os.environ['SHAPEFILE']);A=pd.read_csv(f'{f.W}/입력/area_map_229.csv',dtype={'sigungu_cd':str},encoding='utf-8-sig');nf=lambda x:u.normalize('NFC',str(x));g['r']=g.region.map(nf);A['r']=A.map_region.map(nf)
g=g.merge(A[['r','sigungu_cd']].rename(columns={'sigungu_cd':'cd'}),on='r',validate='one_to_one');assert len(g)==229
pr=[('A','2011–2015',2011,2015),('B','2016–2019',2016,2019),('C','2020–2024',2020,2024)];bins=[0,.8,.9,.95,1.05,1.1,1.2,9];cols=['#2166ac','#67a9cf','#d1e5f0','#f7f7f7','#fddbc7','#ef8a62','#b2182b'];lab=['<0.80','0.80–0.89','0.90–0.94','0.95–1.04','1.05–1.09','1.10–1.19','≥1.20']
fig,axs=plt.subplots(1,3,figsize=(13,5.5));M=[]
for ax,(L,t,a,b) in zip(axs,pr):
    d=f.B[f.B.year.between(a,b)].groupby('sigungu_cd')[['cases','E_std']].sum();d['sir']=d.cases/d.E_std;x=g.merge(d,left_on='cd',right_index=True,how='left');assert x.sir.notna().all()
    x['c']=[cols[k] for k in pd.cut(x.sir,bins,right=False,labels=False)];x.plot(ax=ax,color=x.c,edgecolor='#777777',linewidth=.25);ax.set_axis_off();ax.set_title(t,fontsize=14,pad=2);ax.text(.01,.97,L,transform=ax.transAxes,fontsize=26,fontweight='bold',va='top')
    ax.annotate('N',xy=(.92,.97),xytext=(.92,.81),xycoords='axes fraction',ha='center',fontsize=20,fontweight='bold',arrowprops=dict(arrowstyle='<-',lw=0) if False else None)
    ax.annotate('',xy=(.92,.93),xytext=(.92,.80),xycoords='axes fraction',arrowprops=dict(arrowstyle='-|>',lw=2.6,color='k'));M.append(d.assign(period=t).reset_index()[['sigungu_cd','period','cases','E_std','sir']])
    for tx in ax.texts:
        if tx.get_text()=='N':tx.set_position((.92,.945));tx.set_va('bottom')
fig.legend([plt.Rectangle((0,0),1,1,fc=c,ec='#777777') for c in cols],lab,loc='lower center',ncol=7,frameon=False,fontsize=11,title='Observed-to-expected ratio');fig.subplots_adjust(left=.01,right=.99,top=.93,bottom=.13,wspace=.02);fig.savefig(f'{O}/Figure2.png',dpi=300);plt.close(fig)
pd.concat(M).to_csv(f'{O}/Figure2_값.csv',index=False)
def forest(models,fn,size,vs):
    n=len(models);fig,ax=plt.subplots(figsize=size);V=vs[::-1]
    for k,(i,l,c,m) in enumerate(models):
        for y,v in enumerate(V):
            r=f.G[(i,f.col(i,v))];yy=y+(n-1)/2*.13-k*.13;ax.plot([r.irr_lo,r.irr_hi],[yy,yy],color=c,lw=1.5);ax.plot(r.irr,yy,m,color=c,ms=5,mfc=c if r.credible else 'white',label=l if y==0 else None)
    ax.axvline(1,color='k',lw=.8,ls='--');ax.set_xscale('log');ax.set_yticks(range(len(V)));ax.set_yticklabels([f.LB[v] for v in V]);tk=[.82,.86,.90,.94,.96,.98,1,1.02] if size[0]<9 and any(i=='P_W1' for i,*_ in models) else [.82,.86,.90,.94,.98,1.02]+[1];lo,hi=ax.get_xlim();tk=sorted(t for t in tk if lo<=t<=hi);ax.set_xticks(tk);ax.set_xticklabels([f'{t:g}' for t in tk]);ax.minorticks_off();ax.set_xlabel('Ratio per 1 SD (95% credible interval)')
    for y in range(len(V)-1):ax.axhline(y+.5,color='#dddddd',lw=.6)
    h=[plt.Line2D([],[],color=c,marker=m,ls='-',ms=6) for _,_,c,m in models];l=[x[1] for x in models];fig.legend(h,l,loc='lower center',ncol=4 if n>4 else n,frameon=False,fontsize=9);fig.tight_layout(rect=(0,.07,1,1));fig.savefig(f'{O}/{fn}',dpi=300);plt.close(fig)
forest([('S1_main','Primary model','#111111','o'),('A_E_sex','Sex-only E','#e08214','s'),('A_E_crude','Crude E','#b35806','D'),('K_KH_II','Interaction type II','#1b7837','^'),('K_KH_III','Interaction type III','#2166ac','v'),('K_KH_IV','Interaction type IV','#762a83','P')],'Figure3.png',(8.6,8.2),f.H)
forest([('S1_main','2011–2024','#111111','o'),('P_W1','2011–2015','#1b7837','s'),('P_W2','2016–2019','#e08214','^'),('P_W3','2020–2024','#2166ac','D'),('T_2016_2024','2016–2024','#d1495b','v'),('T_2018_2024','2018–2024','#762a83','P')],'Figure4.png',(8.6,8.2),f.H)
print('그림 4개')
