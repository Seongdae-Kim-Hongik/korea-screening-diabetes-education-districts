"""Compute every number reported in the paper from the fixed inputs and results. No new fitting or judgement. F[key]=string. Result-file hashes are checked first."""
import csv,hashlib,json,math,os,re
import pandas as pd
W=os.environ['DMT_ROOT']
def check_hash():
    n=0
    for f in('00_SHA256_결과.txt','00_SHA256_적합전.txt'):
        for l in open(f'{W}/{f}',encoding='utf-8'):
            h,p=l.rstrip('\n').split('  ',1);q=p if os.path.isabs(p) else f'{W}/{p}'
            assert hashlib.sha256(open(q,'rb').read()).hexdigest()==h,p;n+=1
    return n
NH=check_hash()
R=pd.read_csv(f'{W}/요약/모형별_계수.csv');J=pd.read_csv(f'{W}/요약_판정/판정.csv',keep_default_na=False).set_index('variable')
FM=pd.read_csv(f'{W}/목록/고정_모형.csv',keep_default_na=False).set_index('id');SG=pd.read_csv(f'{W}/목록/고정_서명.csv').set_index('id')
WA=pd.read_csv(f'{W}/요약/적합도_전체.csv').set_index('id');CP=pd.read_csv(f'{W}/요약/예측점검_CPO_PIT.csv').iloc[0]
P=pd.read_csv(f'{W}/02_데이터/panel_DMT_3206.csv',dtype={'sigungu_cd':str},encoding='utf-8-sig');Z=pd.read_csv(f'{W}/02_데이터/DMT_결과_분모_E_3206.csv',dtype={'sigungu_cd':str},encoding='utf-8-sig')
B=P[P.excluded==0];H=list(J.index);FO=['urban_population_share','physicians_per_1000','sex_ratio','fiscal_autonomy','pop80_share']
LB={'walking_rate':'Walking','moderate_pa_rate':'Moderate-or-higher physical activity','public_sport_fac_per100k':'Public sports facilities','village_sport_fac_per100k':'Village sports facilities','obesity_rate':'Obesity (self-reported)','smoking_rate':'Current smoking','high_risk_drinking':'High-risk drinking','general_recipient_rate':'Livelihood-benefit recipients','university_graduate_share':'University graduates','screening_uptake':'Screening uptake','urban_population_share':'Urban population','physicians_per_1000':'Physicians','sex_ratio':'Sex ratio','fiscal_autonomy':'Fiscal autonomy','pop80_share':'Population aged 80 years or older'}
G={(r.id,r.variable):r for r in R.itertuples()}
def col(i,v):
    if i.startswith('A_lag'):return f'lag{i[5]}_{v}'
    if i=='A_spatial_plus':return f'sp_{v}'
    ed={'T_edu_incl_enrolled':'university_level_share_incl_enrolled','T_edu_each':'university_graduate_share_each','T_edu_fixed2015':'university_graduate_share_fixed2015'}
    if v=='university_graduate_share' and i in ed:return ed[i]
    if v=='general_recipient_rate' and i=='T_total_recipient_2013':return 'total_recipient_rate_2013_2024'
    if v=='village_sport_fac_per100k' and i=='T_village_relocated':return 'village_sport_relocated'
    return v
def num(x):   # values that round to 1 get extra digits until they differ from 1
    for k in range(4,10):
        s=f'{x:.{k}f}'
        if float(s)!=1 or x==1:return s
    return s
def ci(i,v,star=True,br=' ',est=True):
    r=G.get((i,col(i,v)))
    if r is None:return '—'
    return (num(r.irr)+br if est else '')+f'({num(r.irr_lo)}, {num(r.irr_hi)})'+('*' if star and r.credible else '')
def e(i,v):return num(G[(i,col(i,v))].irr)
def keep(i,v):
    r=G.get((i,col(i,v)));m=G[('S1_main',v)];return None if r is None else bool(r.credible) and (r.mean>0)==(m.mean>0)
VIF=pd.read_csv(f'{W}/03_검증/03_VIF.csv');v0=VIF[VIF.step.astype(str)=='0'];w2=VIF[VIF.step.astype(str)=='W2']
CS=pd.read_csv(os.environ['COVARIATE_FLAGS'],dtype={'sigungu_cd':str},encoding='utf-8-sig').merge(B[['sigungu_cd','year']],on=['sigungu_cd','year'])
def st(v,pat):return int(CS[(CS.variable==v)&CS.flag.str.contains(pat,regex=True)].shape[0])
yr=Z.groupby('year')[['cases','offset']].sum();i0=lambda x:f'{int(round(x)):,}'
edges=lambda f:(lambda t:sum(int(l.split()[1]) for l in t[1:] if l.strip())//2)(open(f'{W}/입력/{f}').read().strip().split('\n'))
rk=lambda i:re.search(r'rankdef=(\d+)',FM.formula[i]).group(1)
es=B.E_std/B.E_sex;MV=lambda d:d
F=dict(n_district='229',n_cells=i0(len(P)),n_fit=i0(len(B)),n_excl=str(int((P.excluded==1).sum())),cases=i0(Z.cases.sum()),exam=i0(Z.offset.sum()),cases_fit=i0(B.cases.sum()),exam_fit=i0(B.offset.sum()),
 sh11=f'{yr.cases[2011]/yr.offset[2011]*100:.2f}',sh24=f'{yr.cases[2024]/yr.offset[2024]*100:.2f}',es_min=f'{es.min():.3f}',es_max=f'{es.max():.3f}',zero=str(int((Z.cases==0).sum())),
 vif=f'{v0.VIF.max():.2f}',vif_edu=f"{v0[v0.variable=='university_graduate_share'].VIF.iloc[0]:.2f}",vif_w2=f'{w2.VIF.max():.2f}',
 edu_obs=str(st('university_graduate_share','^관측')),edu_int=i0(st('university_graduate_share','^보간')),edu_cf=str(st('university_graduate_share','^이월')),edu_sj=str(st('university_graduate_share','세종 2013')),
 pa_int=str(st('moderate_pa_rate','^보간')),fac_int=str(st('public_sport_fac_per100k','^보간')),fac_zero=str(st('public_sport_fac_per100k','0개 확인')),ob_int=str(st('obesity_rate','^보간')),vil_int=str(st('village_sport_fac_per100k','^보간')),jeju=str(st('fiscal_autonomy','제주')),hr_zero=str(st('hit_and_run_rate','0건 확인')),
 n_models=str(len(FM)),n_alt=str((FM.group=='대안43').sum()),n_str=str((FM.group=='구조12').sum()),n_lik=str((FM.role=='비교용 우도').sum()),n_part=str(sum(1 for i in FM.index if pd.read_csv(f'{W}/입력/panel_kit.csv',usecols=['year',FM.rows[i]]).query(f'{FM.rows[i]}==1').year.nunique()<14)),
 g593=str(edges('graph_593.graph')),g577=str(edges('graph_g577.graph')),k3=str(edges('graph_knn3.graph')),k4=str(edges('graph_knn4.graph')),k5=str(edges('graph_knn5.graph')),rk2=rk('K_KH_II'),rk3=rk('K_KH_III'),rk4=rk('K_KH_IV'),
 cpo=f'{CP.mean_neg_log_cpo:.4f}',cpo_n=i0(CP.n_used),cpo_bad=str(int(CP.n_failure_or_missing)),pit_min=str(int(min(CP[f'pit_bin{b:02d}'] for b in range(1,11)))),pit_max=str(int(max(CP[f'pit_bin{b:02d}'] for b in range(1,11)))),pit_exp=str(int(CP.n_rows/10)))
assert FM.loc['S1_main','vars'].split(';')==H+FO
for i in WA.index:F['w_'+i]=f'{WA.waic[i]:,.1f}' if not math.isnan(WA.waic[i]) else 'NA'
for i in WA.index:F['p_'+i]=f'{WA.p_eff[i]:,.1f}' if not math.isnan(WA.p_eff[i]) else 'NA'
for i in SG.index:F['n_'+i]=i0(SG.n_rows[i])
for v in H:F['k_'+v]=str(int(J.k_same_credible[v]))
GR={'강건':'Robust','대체로 강건':'Mostly robust','민감':'Sensitive','뚜렷한 연관 없음':'No clear association'}
if __name__=='__main__':print(NH);print({k:v for k,v in F.items() if not k.startswith(('w_','p_','n_A','n_K','n_T','n_L','n_O'))})
