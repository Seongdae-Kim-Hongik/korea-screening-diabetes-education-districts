"""Move the fixed model list into the common kit inputs (panel_kit.csv, models_kit.csv, config.json). No model fitting.
cases are copied as they are and never used to build new values (standardisation, lags, interactions, Spatial+, offset). The offset uses only E_std and the denominator."""
import os,json,numpy as np,pandas as pd
W=os.environ['DMT_ROOT'];out=f'{W}/입력'
for f in('panel_kit.csv','models_kit.csv','대응표_모형.csv'):assert not os.path.exists(f'{out}/{f}'),f
assert not os.path.exists(f'{W}/config.json')
D=pd.read_csv(f'{W}/02_데이터/panel_DMT_3206.csv',dtype={'sigungu_cd':str},encoding='utf-8-sig',float_precision='round_trip')
A=pd.read_csv(f'{out}/area_map_229.csv',dtype={'sigungu_cd':str},encoding='utf-8-sig')[['sigungu_cd','area']];D=D.merge(A,on='sigungu_cd',validate='many_to_one').sort_values(['year','area']).reset_index(drop=True);assert len(D)==3206
O=pd.read_csv(f'{W}/04_사양/models_DMT.csv',encoding='utf-8-sig',keep_default_na=False);X=pd.read_csv(f'{W}/04_사양/expected_region_year.csv.gz',dtype={'sigungu_cd':str});want={i:set(zip(g.sigungu_cd,g.year)) for i,g in X.groupby('id')}
base=(D.excluded==0).values;ky=list(zip(D.sigungu_cd,D.year))
main=O[O.id=='S1_main'].vars.iloc[0].split(';');H,F=main[:10],main[10:]
P=pd.DataFrame({'sigungu_cd':D.sigungu_cd,'area':D.area,'year':D.year,'fit':base.astype(int),'cases':D.cases.astype(int),'offset_n':D.offset.astype(int)})
for e in('E_std','E_sex','E_crude'):P[e]=D[e]
q=D.E_std/D.offset;assert ((q>0)&(q<1)).all();P['off_std']=np.log(q)-np.log1p(-q)
P['sido_year']=pd.factorize(D.sigungu_cd.str[:2]+'_'+D.year.astype(str))[0]+1
raw=sorted({v for s in O.vars for v in s.split(';')});Z={}
for v in raw:
    x=D[v].astype(float);ok=base&x.notna();P[v]=Z[v]=(x-x[ok].mean())/x[ok].std(ddof=0)
for l in(1,2):
    src={k:i for i,k in enumerate(ky) if base[i]};j=np.array([src.get((a,y-l),-1) for a,y in ky])
    for v in H:P[f'lag{l}_{v}']=np.where(j>=0,Z[v].values[j],np.nan)
P['post2020']=(D.year>=2020).astype(int)
for v in H:P[f'{v}_x_post']=Z[v]*P.post2020
t=[int(x) for x in open(f'{out}/graph_593.graph').read().split()];n=t[0];Q=np.zeros((n,n));i=1
for _ in range(n):
    a,k=t[i],t[i+1]
    for b in t[i+2:i+2+k]:Q[a-1,b-1]=-1
    Q[a-1,a-1]=k;i+=2+k
assert (Q==Q.T).all();w,U=np.linalg.eigh(Q);c0=int((w<1e-8).sum());gap=w[c0+23]-w[c0+22];print('연결성분',c0,'고유값 간격',gap);assert gap>1e-6
B=np.column_stack([np.ones(3200),U[D.area.values[base]-1][:,c0:c0+23]]);dm=0;QQ=np.linalg.qr(B)[0]
for v in main:
    y=Z[v].values[base];r=y-np.einsum('ij,j->i',B,np.linalg.lstsq(B,y,rcond=None)[0]);r2=y-np.einsum('ij,j->i',QQ,np.einsum('ij,i->j',QQ,y));f=lambda e:(e-e.mean())/e.std();dm=max(dm,np.abs(f(r)-f(r2)).max());c=np.full(3206,np.nan);c[base]=f(r);P[f'sp_{v}']=c
print('Spatial+ 두 방법 최대 차',dm);assert dm<1e-8
NO={'F_forced_poisson':'키트의 비교용 우도는 변수가 주모형과 같아야 함(통제 변수만 있는 모형은 이 역할로 넣을 수 없음)','CHK_ppc':'키트는 config=FALSE로 고정. 같은 사양의 두 번째 적합도 받지 않음. 주모형 출력의 CPO·PIT는 보고하지만 이 모형을 대신하는 것은 아님','CHK_2024_conditional':'키트는 결과가 NA인 행을 받지 않음'}
SD={'typeI':[]};rows={};MM=[];MP=[];fam={'nbinomial':0}
ST={'A_rw2':'rw2','A_ar1':'ar1','A_sido_year':'sidoyear','K_no_spatial':'nospatial','K_iid':'iid','K_icar':'icar','K_prior_phi_flat':'pcC','K_prior_relaxA':'pcA','K_prior_relaxB':'pcB','K_KH_II':'KH2','K_KH_III':'KH3','K_KH_IV':'KH4','P_typeI':'typeI','V_poisson_olre':'typeI','V_binomial_olre':'typeI'}
for m in O.to_dict('records'):
    i=m['id'];V=m['vars'].split(';')
    if i in NO or m['실행']==0:MP.append(dict(id=i,상태='하지 않음',이유=NO.get(i,'T_edu_removed와 같은 모형이므로 그 값을 옮김')));continue
    V2=[(f"lag{m['src'][3]}_{v}" if v in H else v) if m['src'].startswith('lag') else f'sp_{v}' if m['src']=='splus' else v for v in V]
    if i=='P_covid_interaction':V2+=['post2020']+[f'{v}_x_post' for v in H]
    r=tuple(k in want[i] for k in ky);assert sum(r)==m['n_rows']==len(want[i]),i
    if r not in rows:rows[r]='fit' if r==tuple(base) else f'rows_{i}';P[rows[r]]=np.array(r).astype(int)
    b=m['family'] in('binomial','betabinomial');g=m['graph'];gn={'593':'g593','577':'g577'}.get(g,g)
    role='주모형' if i=='S1_main' else '비교용 우도' if m['비교용우도'] else '대안' if i.startswith('A_') else '구조' if i.startswith('K_') else '음성대조' if i.startswith('N_') else '민감도'
    grp='대안43' if i.startswith('A_') else '구조12' if i.startswith('K_') else ''
    MM.append(dict(id=i,batch=m['묶음'],group=grp,role=role,family=m['family'],y='cases',ecol='' if b else m['ecol'],ntcol='offset_n' if b else '',offcol='off_std' if b else '',vars=';'.join(V2),struct=ST.get(i,'main'),graph=gn,rows=rows[r],cpo=int(i=='S1_main'),need_waic=int(i=='S1_main' or bool(m['비교용우도'])),timeout=m['timeout'],note=''))
    MP.append(dict(id=i,상태='실행',이유=''))
MM=pd.DataFrame(MM);MP=pd.DataFrame(MP);assert len(MM)==105 and (MP.상태=='하지 않음').sum()==4 and (MM.role=='비교용 우도').sum()==5 and (MM.group=='대안43').sum()==43 and (MM.group=='구조12').sum()==12
P.to_csv(f'{out}/panel_kit.csv',index=False,encoding='utf-8',float_format='%.17g',na_rep='');MM.to_csv(f'{out}/models_kit.csv',index=False,encoding='utf-8');MP.to_csv(f'{out}/대응표_모형.csv',index=False,encoding='utf-8')
C=dict(ho='project',mock=False,panel='입력/panel_kit.csv',models='입력/models_kit.csv',area_map='입력/area_map_229.csv',graphs={k:f'입력/graph_{v}.graph' for k,v in(('g593','593'),('g577','g577'),('knn3','knn3'),('knn4','knn4'),('knn5','knn5'))},n_area=229,year_start=2011,n_time=14,base_rows='fit',base_n_rows=3200,main_id='S1_main',hyp_vars=H,control_vars=F,group_denominators={'대안43':43,'구조12':12},criteria=dict(credible_same_min=[41,43],same_direction_min=[41,43]))
json.dump(C,open(f'{W}/config.json','w'),ensure_ascii=False,indent=1)
print('모형',len(MM),MM.groupby('role').size().to_dict(),'행 표시 열',len(set(rows.values())),'패널 열',P.shape[1])
