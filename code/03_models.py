"""Model list and expected rows. No model fitting. Column format follows an earlier model list; only the format is adapted to the kit (ids, formulas, rows and denominators are not changed)."""
import os,pandas as pd,numpy as np
W=os.environ['DMT_ROOT'];D=pd.read_csv(f'{W}/02_데이터/panel_DMT_3206.csv',dtype={'sigungu_cd':str},encoding='utf-8-sig')
D['sido']=D.sigungu_cd.str[:2];Y=D.year.values;base=(D.excluded==0).values
F=['urban_population_share','physicians_per_1000','sex_ratio','fiscal_autonomy','pop80_share']
H=['walking_rate','moderate_pa_rate','public_sport_fac_per100k','village_sport_fac_per100k','obesity_rate','smoking_rate','high_risk_drinking','general_recipient_rate','university_graduate_share','screening_uptake']
REC,EDU,VIL=H[7],H[8],H[3];S1=H+F;NEG=['hit_and_run_rate','traffic_culture_index','fires_per_10000']
SP="f(area,model='bym2',graph=g,scale.model=TRUE,constr=TRUE,hyper=pc)";TI="f(time,model='rw1',values=1:14,scale.model=TRUE,hyper=pcp)";IT="f(yiid,model='iid',values=1:14,hyper=pcp)"
rp=lambda a,b:[b if v==a else v for v in S1];M=[];R=[]
def add(id,block,vars=S1,rule=None,cond='excluded==0',fam='nbinomial',e='E_std',sp=SP,ti=TI,extra=(),src='',graph='593',lik=0,den='넣지 않음',note='',n=None,timeout=0):
    r=base.copy()
    if rule is not None:r&=rule
    if src.startswith('lag'):
        ok=set(zip(D.sigungu_cd[base],D.year[base]));r&=np.array([(a,y-int(src[3])) in ok for a,y in zip(D.sigungu_cd,Y)])
    real=[v for v in vars if v in D.columns];assert not D.loc[r,real].isna().any().any(),(id,D.loc[r,real].isna().sum())
    if n is not None:assert r.sum()==n,(id,r.sum(),n)
    off=['offset(off)'] if fam in('binomial','betabinomial') else []
    M.append(dict(id=id,묶음=block,분모=den,family=fam,ecol=e,vars=';'.join(vars),extra=';'.join(extra),formula='cases ~ '+'+'.join(x for x in ['1',*vars,*extra,sp,ti,IT,*off] if x),src=src,graph=graph,행조건=cond,n_rows=int(r.sum()),비교용우도=lik,timeout=timeout,비고=note))
    R.extend((id,a,y) for a,y in zip(D.sigungu_cd[r],D.year[r]))
A='대안(43)';K='넣지 않음(구조 12개, 따로 보고)'
add('S1_main','주모형',n=3200,note='첫 적합 대상')
# 43 alternatives = E 2 + graph 1 + period 3 + single year 14 + province 17 + time/space structure 4 + lag 2
for e in('E_sex','E_crude'):add(f'A_{e}','대안: E',e=e,den=A)
add('A_graph577','대안: 그래프',graph='577',den=A)
add('A_drop_2020_2021','대안: 기간',rule=~np.isin(Y,[2020,2021]),cond='excluded==0 & year not in (2020,2021)',den=A,n=2742)
add('A_odd_years','대안: 기간',rule=Y%2==1,cond='excluded==0 & 홀수 해',den=A,n=1600);add('A_even_years','대안: 기간',rule=Y%2==0,cond='excluded==0 & 짝수 해',den=A,n=1600)
for y in range(2011,2025):add(f'A_drop_year_{y}','대안: 한 해 제외',rule=Y!=y,cond=f'excluded==0 & year!={y}',den=A,note={2015:'체육시설 보간 해 제외와 같음',2018:'중강도 보간 해·문진 형식 변경 첫해 제외와 같음',2019:'비만 보간 해 제외와 같음'}.get(y,''))
sd=sorted(D.sido.unique());assert len(sd)==17
for s in sd:add(f'A_drop_sido_{s}','대안: 시도 제외',rule=(D.sido!=s).values,cond=f'excluded==0 & sido!={s}',den=A,note='제주 2곳 제외(재정자주도 도 값)와 같음' if s=='39' else '')
add('A_rw2','대안: 구조',ti=TI.replace('rw1','rw2'),den=A);add('A_ar1','대안: 구조',ti="f(time,model='ar1',values=1:14,hyper=list(prec=list(prior='pc.prec',param=c(0.5,0.01))))",den=A)
add('A_sido_year','대안: 구조',extra=["f(sido_year,model='iid',hyper=pcp)"],den=A);add('A_spatial_plus','대안: 구조',src='splus',den=A,note='주분석 3,200행에서 가설·통제 15개를 그래프 고유벡터(연결성분+23개)에 회귀한 잔차, 잔차만 다시 표준화')
add('A_lag1','대안: 지연',src='lag1',den=A,n=2971,note='가설 10개만 1년 전 값, 연도로 연결, 뺀 칸 값은 쓰지 않음');add('A_lag2','대안: 지연',src='lag2',den=A,n=2742,note='가설 10개만 2년 전 값')
assert sum(m['분모']==A for m in M)==43
# 12 structural models (reported separately)
add('K_no_spatial','구조',sp='',den=K);add('K_iid','구조',sp="f(area,model='iid',hyper=pcp)",den=K);add('K_icar','구조',sp="f(area,model='besag',graph=g,scale.model=TRUE,constr=TRUE,hyper=pcp)",den=K)
for k in(3,4,5):add(f'K_knn{k}','구조',graph=f'knn{k}',den=K)
for nm,h in(('phi_flat','pcC'),('relaxA','pcA'),('relaxB','pcB')):add(f'K_prior_{nm}','구조',sp=SP.replace('hyper=pc)',f'hyper={h})'),den=K,note='Prior values are the kit settings pcA, pcB and pcC')
for ty in('II','III','IV'):add(f'K_KH_{ty}','구조',extra=["f(st,model='generic0',Cmatrix=KHQ,rankdef=KH_rankdef,constr=FALSE,extraconstr=KHC,hyper=pcp,values=1:3206)"],den=K,n=3200,timeout=5400 if ty=='IV' else 0,note='잠재칸 3,206개·제약 유지, 정해진 6칸만 빠짐')
assert sum(m['분모']==K for m in M)==12
# Education and data-handling models
B='교육·자료 처리'
add('T_edu_removed',B,[v for v in S1 if v!=EDU],note='교육을 뺀 모형. 주모형은 교육 포함')
for nm,v in(('incl_enrolled','university_level_share_incl_enrolled'),('each','university_graduate_share_each'),('fixed2015','university_graduate_share_fixed2015')):add(f'T_edu_{nm}',B,rp(EDU,v),n=3200)
add('T_edu_2015_2020',B,rule=(Y>=2015)&(Y<=2020),cond='excluded==0 & 2015<=year<=2020',n=1374);sj=((D.key=='세종시|세종시')&D.year.isin([2013,2014])).values
add('T_drop_sejong_2013_2014',B,rule=~sj,cond='excluded==0 & 세종 2013–2014 제외',n=3198);add('T_drop_gongju_2011',B,rule=~((D.key=='충청남도|공주시')&(D.year==2011)).values,cond='excluded==0 & 공주 2011 제외',n=3199)
add('T_total_recipient_2013',B,rp(REC,'total_recipient_rate_2013_2024'),rule=D.total_recipient_rate_2013_2024.notna().values,cond='excluded==0 & 전체 수급률 관측',n=2746);add('T_village_relocated',B,rp(VIL,'village_sport_relocated'),n=3200)
add('T_2016_2024',B,rule=Y>=2016,cond='excluded==0 & year>=2016',n=2061);add('T_2018_2024',B,rule=Y>=2018,cond='excluded==0 & year>=2018',n=1603,note='문진 응답 형식이 바뀐 2018년 이후')
add('T_add_clinics',B,H+['clinics_per100k']+F,n=3200)
for v in NEG:add(f'N_{v}','음성대조 노출',S1+[v],rule=D[v].notna().values,cond=f'excluded==0 & {v} 관측',n=3157 if v==NEG[1] else 3200)
for nm,a,b,n in(('W1',2011,2015,1139),('W2',2016,2019,916),('W3',2020,2024,1145)):add(f'P_{nm}','구간',rule=(Y>=a)&(Y<=b),cond=f'excluded==0 & {a}<=year<={b}',n=n,note='W2의 VIF 11.07(80세 이상)은 그대로 보고, 변수 유지' if nm=='W2' else '')
add('P_covid_interaction','구간',extra=['post2020']+[f'{v}:post2020' for v in H],n=3200,note='2020년 이후=1. 계수는 유행의 효과로 해석하지 않음');add('P_typeI','구조(Type I)',extra=["f(id,model='iid',hyper=pcp)"],n=3200)
for v in H:add(f'L_drop_{v}','변수 하나씩 빼기(기록만)',[x for x in S1 if x!=v],note='T_edu_removed와 같은 모형, 한 번만 적합' if v==EDU else '')
for v in H:add(f'O_only_{v}','변수 하나씩 넣기(기록만)',[v]+F)
add('F_forced_nbinomial','통제만(기록만)',F);add('F_forced_poisson','우도 비교',F,fam='poisson',lik=1,timeout=900)
for nm,fam,x in(('poisson','poisson',()),('poisson_olre','poisson',("f(obs,model='iid',hyper=pcp)",)),('binomial','binomial',()),('betabinomial','betabinomial',()),('binomial_olre','binomial',("f(obs,model='iid',hyper=pcp)",))):add(f'V_{nm}','우도 비교',fam=fam,extra=x,lik=1,timeout=900,n=3200,note='이항 계열은 OR. off=logit(E_std/offset), Ntrials=offset' if 'binomial' in fam else '')
ok={l:set((a,y) for i,a,y in R if i==f'A_lag{l}') for l in(1,2)};ky=list(zip(D.sigungu_cd,D.year))
for l in(1,2):add(f'C_lag{l}rows','비교용(같은 행)',rule=np.array([k in ok[l] for k in ky]),cond=f'A_lag{l}와 같은 행')
add('C_trafficrows','비교용(같은 행)',rule=D[NEG[1]].notna().values,cond='교통문화지수 관측 행',n=3157);add('C_from2013','비교용(같은 행)',rule=Y>=2013,cond='excluded==0 & year>=2013',n=2746)
add('CHK_ppc','예측 점검',note='주모형 재적합(config=TRUE), 사후예측 점검. 모형 수에 넣지 않음');add('CHK_2024_conditional','예측 점검',note='2024년 결과 229칸을 NA로 둠(행 3,200개, 관측 2,971개). E에 2024년 정보가 있어 실제 예측이 아닌 조건부 점검. 키트 지원 여부 확인 필요')
M=pd.DataFrame(M);M.loc[M.id=='L_drop_'+EDU,'비고']='T_edu_removed와 같은 모형(실행하지 않고 값을 옮김)';M['실행']=np.where(M.id=='L_drop_'+EDU,0,1);M['n_case_na']=np.where(M.id=='CHK_2024_conditional',229,0)
assert M.id.is_unique and M.n_rows.min()>900;M.insert(0,'번호',range(1,len(M)+1));M.to_csv(f'{W}/04_사양/models_DMT.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(R,columns=['id','sigungu_cd','year']).to_csv(f'{W}/04_사양/expected_region_year.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print(len(M),'실행',M.실행.sum(),'비교용 우도',M.비교용우도.sum());print(M.groupby('묶음',sort=False).size().to_string());print(D.loc[D.key=='대구시|군위군','sigungu_cd'].iloc[0])
