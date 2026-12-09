"""Education figure: ratio per 1 SD of university graduates across whole model groups (no new fitting).
Loads 10_facts.py in the same way as 11_figures.py and writes 교육_모형비교.png to ../그림."""
import importlib.util,os
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
H0=os.path.dirname(os.path.abspath(__file__));s=importlib.util.spec_from_file_location('f',f'{H0}/10_facts.py');f=importlib.util.module_from_spec(s);s.loader.exec_module(f)
E1='university_graduate_share';OUT=f'{H0}/../그림';os.makedirs(OUT,exist_ok=True)
# Education figure: shows whole model groups (E 3, structure 12 + type I, education definition 4, periods, lags 2, Spatial+ etc.), not selected estimates
GRP=[('Expected counts',[('S1_main','Primary E (sex and estimated age)'),('A_E_sex','Sex-only E'),('A_E_crude','Crude E')]),
('Space–time and spatial structure',[('K_KH_II','Interaction type II'),('K_KH_III','Interaction type III'),('K_KH_IV','Interaction type IV'),('P_typeI','Interaction type I'),('K_no_spatial','No spatial effect'),('K_iid','Independent district effect'),('K_icar','ICAR'),('K_knn3','3 nearest neighbours'),('K_knn4','4 nearest neighbours'),('K_knn5','5 nearest neighbours'),('K_prior_phi_flat','Alternative prior 1'),('K_prior_relaxA','Alternative prior 2'),('K_prior_relaxB','Alternative prior 3'),('A_graph577','577-link graph'),('A_spatial_plus','Spatial+')]),
('Time effects and lags',[('A_rw2','Second-order random walk'),('A_ar1','AR(1) time effect'),('A_sido_year','Province-by-year effect'),('A_lag1','One-year lag'),('A_lag2','Two-year lag')]),
('Education definition',[('T_edu_incl_enrolled','Including enrolled and left'),('T_edu_each','Graduates at each level'),('T_edu_fixed2015','Fixed at 2015')]),
('Period',[('P_W1','2011–2015'),('P_W2','2016–2019'),('P_W3','2020–2024'),('T_edu_2015_2020','2015–2020'),('T_2016_2024','2016–2024'),('T_2018_2024','2018–2024'),('A_drop_2020_2021','Excluding 2020–2021'),('A_odd_years','Odd years'),('A_even_years','Even years')])]
assert {i for _,g in GRP for i,_ in g}>={i for i in f.FM.index if f.FM.group[i]=='구조12'}
assert {i for i in f.FM.index if f.FM.group[i]=='대안43' and not i.startswith(('A_drop_year_','A_drop_sido_'))}<={i for _,g in GRP for i,_ in g}
plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.spines.top':False,'axes.spines.right':False});fig,ax=plt.subplots(figsize=(7.4,8.6));y=0;yt=[];yl=[];C=['#111111','#2166ac','#762a83','#1b7837','#d1495b']
for (g,ms),c in zip(GRP,C):
    ax.text(.8,y,g,fontweight='bold',color=c,va='center',fontsize=9.5);y-=1
    for i,l in ms:
        r=f.G[(i,f.col(i,E1))];ax.plot([r.irr_lo,r.irr_hi],[y,y],color=c,lw=1.6);ax.plot(r.irr,y,'o',color=c,mfc=c if r.credible else 'white',ms=4.5);yt.append(y);yl.append(l);y-=1
    y-=.35
ax.axvline(1,color='k',ls='--',lw=.8);ax.axvline(f.G[('S1_main',E1)].irr,color='#999999',ls=':',lw=1);ax.set_yticks(yt);ax.set_yticklabels(yl);ax.set_xlim(.8,1.02);ax.set_ylim(y+.2,1);ax.set_xscale('log');ax.set_xticks([.8,.85,.9,.95,1]);ax.set_xticklabels(['0.80','0.85','0.90','0.95','1.00']);ax.minorticks_off();ax.set_xlabel('Ratio per 1 SD of university graduates (95% credible interval)');fig.tight_layout();fig.savefig(f'{OUT}/교육_모형비교.png',dpi=300);plt.close(fig)
print('교육_모형비교.png')
