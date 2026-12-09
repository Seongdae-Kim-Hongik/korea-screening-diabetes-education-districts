"""Cross-check the source tables (local CSV and JSON copies) -> counts and denominators by sex -> recompute E. No model fitting. Earlier E builders and district-matching functions are not used."""
import os,json,unicodedata as u,re,pandas as pd,numpy as np
W=os.environ['DMT_ROOT']
R=os.environ['NHIS_RAW'];J=os.environ['KOSIS_RAW']
N=lambda s:re.sub(r'\s','',u.normalize('NFC',str(s)));Y=range(2011,2025)
L=[]
def log(*a):
    s=' '.join(map(str,a));print(s);L.append(s)
def num(s):return pd.to_numeric(s.astype(str).str.replace(',',''),errors='coerce')
def tab(t):
    f=f'{R}/{t}.csv';c=None
    if os.path.exists(f):
        assert not os.stat(f).st_flags&0x40000000,f
        c=pd.read_csv(f,dtype=str);c['year']=c.PRD_DE.astype(int);c=c[c.year.isin(Y)].copy()
    j=pd.concat([pd.DataFrame(json.load(open(f'{J}/{t}/{y}.json'))) for y in Y]);j['year']=j.PRD_DE.astype(int)
    k=['year','C1','C2','C3']
    for d in [x for x in(c,j) if x is not None]:
        assert not d.duplicated(k).any();d['v']=num(d.DT)
    if c is None: log(t,'CSV 없음, JSON만',len(j))
    else:
        m=c[k+['v','DT']].merge(j[k+['v','DT']],on=k,how='outer',suffixes=('_c','_j'),indicator=True)
        log(t,'CSV',len(c),'JSON',len(j),'한쪽만',int((m._merge!='both').sum()),'값 다름',int(((m._merge=='both')&~((m.v_c==m.v_j)|(m.v_c.isna()&m.v_j.isna()))).sum()))
    log('  비수치 기호',j[j.v.isna()].DT.value_counts(dropna=False).to_dict(),'0 값',int((j.v==0).sum()))
    log('  항목',j[['C3','C3_NM']].drop_duplicates().values.tolist())
    return j
T={t:tab(f'DT_35007_{t}') for t in('N098','N105','N099','N106')}
M=pd.read_csv(os.environ['SCREENING_CODE_MAP'],dtype=str,encoding='utf-8-sig');M=M[['C1','n','t','role']].drop_duplicates()
# One Yeoju-si code (2013-2024) appears only in N098. It is missing from the code map, so it is added explicitly and checked below against national totals and cell counts.
yj=set(M[M.n.isin(['여주시','여주군'])].t);assert len(yj)==1,yj
M=pd.concat([M,pd.DataFrame([dict(C1='15350AC400H140010',n='여주시',t=yj.pop(),role='시군구')])],ignore_index=True)
log('코드표 (C1,n) 중복',int(M.duplicated(['C1','n']).sum()),'| 한 C1이 여러 t',M.groupby('C1').t.nunique().loc[lambda s:s>1].index.tolist())
K=pd.read_csv(os.environ['DISTRICT_CODES'],dtype=str,encoding='utf-8-sig')
REG=[]
def region(t,c3):
    d=T[t];d=d[d.C3==c3].copy();d['n']=d.C1_NM.map(N);x=d.merge(M,on=['C1','n'],how='left',validate='many_to_one')
    un=x[x.t.isna()][['C1','n']].drop_duplicates().values.tolist();log(t,c3,'대응 없는 행(시도·전국이어야 함)',un)
    nat=d[d.C1=='15350AC400Z1'].set_index(['year','C2_NM']).v
    bad=x[x.t.notna()&x.v.isna()];log('  지역 행의 빈값(-)',len(bad),bad[['year','C1','n','t','C2_NM']].values.tolist()[:12])
    x=x[x.t.notna()&x.v.notna()];r=x.groupby(['t','year']).role.agg(set);both=[i for i,s in r.items() if '일반구' in s and '시군구' in s]
    ch=x[pd.MultiIndex.from_frame(x[['t','year']]).isin(both)].groupby(['t','year','C2_NM','role']).v.sum().unstack('role')
    if len(ch): log('  시 행+일반구 행 겹침',len(both),both[:20],'시-구합 차 최대',float((ch['시군구']-ch['일반구']).abs().max()))
    x=x[~(pd.MultiIndex.from_frame(x[['t','year']]).isin(both)&(x.role=='일반구'))]
    REG.append(x[['t','year','C1','n','role']].drop_duplicates().assign(table=t))
    g=x.groupby(['t','year','C2_NM']).v.sum().unstack();tot=g.groupby('year').sum();dif=tot.copy()
    for s in tot: dif[s]=tot[s]-[nat[(y,s)] for y in tot.index]
    log('  칸',len(g),'| 전국 합계와 차(남·여·합계, 14년) 0이 아닌 값',int((dif!=0).sum().sum()),'| 합계≠남+여',int((g['합계']!=g['남자']+g['여자']).sum()));return g
n=region('N105','00303');d=region('N098','001');q=region('N098','005')
pd.concat(REG).to_csv(f'{W}/03_검증/지역대응_사용행.csv',index=False,encoding='utf-8-sig')
z=n.add_prefix('n_').join(d.add_prefix('d_')).join(q[['합계']].rename(columns={'합계':'유질환자_대분류'}))
z.index.names=['sigungu_cd','year'];z=z.reset_index().merge(K[['sigungu_cd','key']],on='sigungu_cd',validate='many_to_one')
full=pd.MultiIndex.from_product([K.sigungu_cd,Y]);miss=[i for i in full if i not in set(zip(z.sigungu_cd,z.year))]
log('229x14 중 없는 칸',miss);log('n>d',int((z['n_합계']>z['d_합계']).sum()),'n=0',int((z['n_합계']==0).sum()),'n>유질환자 대분류',int((z['n_합계']>z['유질환자_대분류']).sum()))
assert not miss and z[['n_합계','n_남자','n_여자','d_합계','d_남자','d_여자','유질환자_대분류']].notna().all().all()
# N105 composition: does the person count equal the N098 'with disease' count?
a=T['N105'];a=a[a.C3=='00301'].set_index(['year','C1','C2']).v;b=T['N098'];b=b[b.C3=='005'].set_index(['year','C1','C2']).v
ab=pd.concat([a,b],axis=1,keys='ab');log('N105 실인원 vs N098 유질환자: 비교',int(ab.notna().all(axis=1).sum()),'다름',int((ab.dropna().a!=ab.dropna().b).sum()),'한쪽만',int(ab.isna().any(axis=1).sum()))
for t in('N098','N105'):
    x=T[t].pivot(index=['year','C1','C2'],columns='C3',values='v')
    if t=='N098':
        e=(x['001']-x['002']-x['003']-x['00401']-x['005']);log('N098 구성합 차≠0',int((e.dropna()!=0).sum()))
# National level: district table vs age table, by sex and age group
for t,tt,c,lab in(('N105','N106','00303','건수'),('N098','N099','001','분모')):
    g=T[tt];g=g[g.C3==c];s=T[t];s=s[(s.C3==c)&(s.C1=='15350AC400Z1')].set_index(['year','C2_NM']).v
    a0=g[g.C1=='001'].set_index(['year','C2_NM']).v;ag=g[g.C1!='001'].groupby(['year','C2_NM']).v.sum()
    log(lab,'지역표 전국-연령표 전국 다른 값',int((s-a0).ne(0).sum()),'| 연령합-전국 다른 값',int((ag-a0).ne(0).sum()),'| 연령구간',g[g.C1!='001'].groupby('year').C1.nunique().unique())
# E
z['cases'],z['offset']=z['n_합계'],z['d_합계'];nt=z.groupby('year')[['n_남자','n_여자','d_남자','d_여자','cases','offset']].transform('sum')
z['E_sex']=z.d_남자*nt.n_남자/nt.d_남자+z.d_여자*nt.n_여자/nt.d_여자;z['E_crude']=z.offset*nt.cases/nt.offset
s=z.groupby('year')[['cases','E_sex','E_crude']].sum();log('연도별 E합-건수합 최대',float((s.E_sex-s.cases).abs().max()),float((s.E_crude-s.cases).abs().max()))
r=z.E_sex/z.E_crude;log('E_sex/E_crude 범위',r.min(),r.max())
# Compare with the earlier E file (columns only; outcome values are not printed)
o=pd.read_csv(os.environ['EARLIER_E']);o['key']=o.key.map(N);zz=z.assign(k=z.key.map(N)).merge(o,left_on=['k','year'],right_on=['key','year'],how='outer',indicator=True,suffixes=('','_old'));bb=zz[zz._merge=='both']
log('옛 DMT_Estd3 비교',len(bb),'한쪽만',zz[zz._merge!='both'][['k','key_old','year','_merge']].values.tolist()[:8],'| 건수 다름',int((bb.cases!=bb.cases_old).sum()),'분모 다름',int((bb.offset!=bb.offset_old).sum()),'E_sex 최대 상대차',float((bb.E_sex/bb.E_sex_old-1).abs().max()))
# Abrupt-change check (counts only, not the values)
z=z.sort_values(['sigungu_cd','year']);
for c,f in(('offset',z.offset),('비율',z.cases/z.offset)):
    md=f.groupby(z.sigungu_cd).transform('median');ft=f/md/((z.cases.groupby(z.year).transform('sum')/z.offset.groupby(z.year).transform('sum')) if c=='비율' else 1);ft=ft/ft.groupby(z.sigungu_cd).transform('median');bad=z[(ft>1.8)|(ft<1/1.8)];log(c,'지역 중앙값의 1.8배 밖',len(bad),bad[['key','year']].values.tolist()[:20])
yr=z.groupby('year')[['cases','offset']].sum();log('전국 연도별 건수/분모/비율(%)',[(int(y),int(a),int(b),round(a/b*100,3)) for y,a,b in yr.itertuples()])

for nme in('창원시','청주시','세종시','제주시','서귀포시','부천시','연기','공주시','군위군'):
    k=z[z.key.str.contains(nme)];h=k.key.unique();reg=pd.concat(REG);cc=reg[reg.t.isin(k.sigungu_cd.unique())&(reg.table=='N105')].groupby('year').agg(코드수=('C1','nunique'),역할=('role',lambda s:'/'.join(sorted(set(s)))))
    log(nme,h,len(k),'칸',cc.reset_index().groupby(['코드수','역할']).year.apply(lambda s:f'{s.min()}-{s.max()}').to_dict())
z=z.rename(columns={'n_남자':'n_m','n_여자':'n_f','d_남자':'d_m','d_여자':'d_f'})
z[['sigungu_cd','key','year','cases','offset','n_m','n_f','d_m','d_f','E_sex','E_crude']].to_csv(f'{W}/02_데이터/DMT_결과_분모_E_3206.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
open(f'{W}/03_검증/01_원천대조_로그.txt','w').write('\n'.join(L))
