"""Approximate sex-by-age E (sensitivity), join with the shared covariate panel, audit of missing and filled cells, VIF. The outcome-covariate relationship is not computed."""
import os,json,unicodedata as u,numpy as np,pandas as pd
W=os.environ['DMT_ROOT'];J=os.environ['KOSIS_RAW']
L=[]
def log(*a):
    s=' '.join(map(str,a));print(s);L.append(s)
S={'sigungu_cd':str}
Z=pd.read_csv(f'{W}/02_데이터/DMT_결과_분모_E_3206.csv',dtype=S,encoding='utf-8-sig',float_precision='round_trip')
V=pd.read_csv(os.environ['COVARIATES'],dtype=S,encoding='utf-8-sig',float_precision='round_trip');F=pd.read_csv(os.environ['COVARIATE_FLAGS'],dtype=S,encoding='utf-8-sig')
A=pd.read_csv(os.environ['SEXAGE_POP'],dtype={'t':str},encoding='utf-8-sig').rename(columns={'t':'sigungu_cd'})
ag=list(A.columns[3:]);assert A[ag].notna().all().all() and (A[ag]>=0).all().all()
t=A.groupby(['sigungu_cd','year'])[ag].sum().sum(axis=1).rename('p').reset_index().merge(V[['sigungu_cd','year','key','population']]);x=t[(t.p-t.population).abs()>0];log('성연령인구 합 vs v2 population 다른 칸',len(x),x[['key','year','p','population']].values.tolist()[:8])
def nat(t,c):
    d=pd.concat([pd.DataFrame(json.load(open(f'{J}/{t}/{y}.json'))) for y in range(2011,2025)]);d=d[(d.C3==c)&(d.C1!='001')&d.C2_NM.isin(['남자','여자'])].copy()
    d['year']=d.PRD_DE.astype(int);d['v']=pd.to_numeric(d.DT.str.replace(',',''),errors='coerce');log(t,c,"'-'",int(d.v.isna().sum()),d[d.v.isna()][['year','C1_NM','C2_NM','DT']].values.tolist());d['v']=d.v.fillna(0)
    d['b']=d.C1_NM.str.replace(' ','').map(lambda s:'15-19' if s.startswith('19세') else '85+' if s.startswith('85') else s.replace('~','-').replace('세',''));return d.rename(columns={'C2_NM':'sex'}).set_index(['year','sex','b']).v
n,d=nat('DT_35007_N106','00303'),nat('DT_35007_N099','001');B=ag[3:];assert set(n.index.levels[2])==set(B)==set(d.index.levels[2]),(n.index.levels[2],B)
Q=A.melt(['sigungu_cd','year','sex'],B,'b','pop');Q['np']=Q.groupby(['year','sex','b'])['pop'].transform('sum')
ix=pd.MultiIndex.from_frame(Q[['year','sex','b']]);Q['ex']=Q['pop']*d.reindex(ix).values/Q.np;Q['rate']=n.reindex(ix).values/d.reindex(ix).values;assert Q[['ex','rate']].notna().all().all()
Q['num']=Q.ex*Q.rate;g=Q.groupby(['sigungu_cd','year','sex'])[['ex','num']].sum();r=(g.num/g.ex).unstack('sex').reset_index()
Z=Z.merge(r,on=['sigungu_cd','year'],validate='one_to_one');Z['E_age_raw']=Z.d_m*Z.남자+Z.d_f*Z.여자
Z['E_agesex_approx']=Z.E_age_raw*Z.groupby('year').cases.transform('sum')/Z.groupby('year').E_age_raw.transform('sum')
chk=[]
for y in range(2011,2025):
    z=Z[Z.year==y];e=0
    for sx,dc in(('남자','d_m'),('여자','d_f')):
        a=A[(A.year==y)&(A.sex==sx)].set_index('sigungu_cd').loc[z.sigungu_cd,B].values;w=a*(np.array([d[y,sx,b] for b in B])/a.sum(0));e=e+z[dc].values*np.einsum('ij,j->i',w,np.array([n[y,sx,b]/d[y,sx,b] for b in B]))/w.sum(1)
    chk.append(np.abs(e*z.cases.sum()/e.sum()/z.E_agesex_approx.values-1).max())
log('E 배열 방식 재계산 최대 상대차',max(chk));assert max(chk)<1e-12
Q2=A.copy();Q2['15-19']=Q2[['0-4','5-9','10-14','15-19']].sum(axis=1);e2=0
for y in range(2011,2025):
    z=Z[Z.year==y];e=0
    for sx,dc in(('남자','d_m'),('여자','d_f')):
        a=Q2[(Q2.year==y)&(Q2.sex==sx)].set_index('sigungu_cd').loc[z.sigungu_cd,B].values;w=a*(np.array([d[y,sx,b] for b in B])/a.sum(0));e=e+z[dc].values*np.einsum('ij,j->i',w,np.array([n[y,sx,b]/d[y,sx,b] for b in B]))/w.sum(1)
    e2=max(e2,np.abs(e*z.cases.sum()/e.sum()/z.E_agesex_approx.values-1).max())
log('0–19세 전체 인구로 바꿨을 때 E 최대 상대차',e2)
q=Z.E_age_raw.groupby(Z.year).sum()/Z.cases.groupby(Z.year).sum();log('근사 E 재척도 전 합/건수 합(연도 범위)',q.min(),q.max())
q=Z.E_agesex_approx/Z.E_sex;log('E_agesex_approx/E_sex 범위',q.min(),q.max(),'5-95%',q.quantile([.05,.95]).tolist())
D=V.merge(Z[['sigungu_cd','year','cases','offset','E_sex','E_crude','E_agesex_approx']],on=['sigungu_cd','year'],validate='one_to_one');assert len(D)==3206
D['E_std']=D.E_agesex_approx   # Primary E: indirect standardisation by sex x 15 age groups using the estimated age structure of examinees (same formula as the earlier definition). E_sex and E_crude are sensitivity analyses
m=D.excluded==0;log('행',len(D),'적합 행',int(m.sum()),'제외',D[~m][['key','year']].values.tolist());assert m.sum()==3200
FO=['urban_population_share','physicians_per_1000','sex_ratio','fiscal_autonomy','pop80_share']
H=['walking_rate','moderate_pa_rate','public_sport_fac_per100k','village_sport_fac_per100k','obesity_rate','smoking_rate','high_risk_drinking','general_recipient_rate','university_graduate_share','screening_uptake']
X=['university_level_share_incl_enrolled','university_graduate_share_each','university_graduate_share_fixed2015','total_recipient_rate_2013_2024','village_sport_relocated','hit_and_run_rate','traffic_culture_index','fires_per_10000','clinics_per100k','diabetes_suspected_share','living_alone_elderly']
R=[]
for v in FO+H+X:
    s=F[F.variable==v];s=s.merge(D.loc[m,['sigungu_cd','year']],on=['sigungu_cd','year']);R.append(dict(variable=v,역할='강제통제' if v in FO else '가설 후보' if v in H else '민감도·음성대조',빈칸=int(D.loc[m,v].isna().sum()),칸상태='; '.join(f'{k} {c}' for k,c in s.flag.value_counts().items()) or '칸 상태 없음'))
R=pd.DataFrame(R);R.to_csv(f'{W}/03_검증/02_변수_빈칸_채움.csv',index=False,encoding='utf-8-sig');log(R.to_string())
assert D.loc[m,FO+H].notna().all().all()
def vif(c,k=m):
    a=D.loc[k,c].astype(float);a=(a-a.mean())/a.std(ddof=0);return pd.Series(np.diag(np.linalg.inv(np.corrcoef(a.values.T))),c)
O=[];c=FO+H;step=0
while True:
    v=vif(c);O+= [dict(step=step,variable=i,VIF=x) for i,x in v.items()];log('VIF 단계',step,v.round(3).to_dict())
    if v.max()<=10:break
    log('제외',v.idxmax(),v.max());c.remove(v.idxmax());step+=1
log('VIF 통과 변수',c)
full=vif(FO+H)
for lab,cc in [('교육 제외',[i for i in c if i!='university_graduate_share'])]+[(f'교육→{a}',[a if i=='university_graduate_share' else i for i in c]) for a in X[:3]]+[('수급률→전체(2013+)',[X[3] if i=='general_recipient_rate' else i for i in c]),('마을→재배치',[X[4] if i=='village_sport_fac_per100k' else i for i in c]),('의원 추가',c+[X[8]])]+[(f'음성대조 {a}',c+[a]) for a in X[5:8]]+[('독거노인 추가',c+[X[10]]),('독거노인(80+ 뺌)',[i for i in c if i!='pop80_share']+[X[10]])]:
    k=m&D[cc].notna().all(axis=1);v=vif(cc,k);O+=[dict(step=lab,variable=i,VIF=x) for i,x in v.items()];log(lab,'행',int(k.sum()),'최대 VIF',v.idxmax(),round(v.max(),3))
for lab,k in(('2016-2024',m&(D.year>=2016)),('W1',m&(D.year<=2015)),('W2',m&D.year.between(2016,2019)),('W3',m&(D.year>=2020))):
    v=vif(c,k);O+=[dict(step=lab,variable=i,VIF=x) for i,x in v.items()];log(lab,'행',int(k.sum()),'최대 VIF',v.idxmax(),round(v.max(),3))
pd.DataFrame(O).to_csv(f'{W}/03_검증/03_VIF.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
D.to_csv(f'{W}/02_데이터/panel_DMT_3206.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
log('2011년 E 합·재계산 확인',all(np.allclose(D.groupby('year')[e].sum(),D.groupby('year').cases.sum()) for e in('E_sex','E_crude','E_agesex_approx')))
open(f'{W}/03_검증/02_패널_VIF_로그.txt','w').write('\n'.join(L))
