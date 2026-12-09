import pandas as pd,os
R=os.environ['NHIS_RAW']+'/';W=os.environ['DMT_ROOT']+'/'
Z=pd.read_csv(W+'02_데이터/DMT_결과_분모_E_3206.csv');Z=Z[Z.key=='경기도|부천시'].set_index('year')
for t,c,col in(('N098','001','offset'),('N105','00303','cases')):
    d=pd.read_csv(f'{R}DT_35007_{t}.csv',dtype=str);d=d[d.C1_NM.str.contains('부천')&(d.C3==c)&(d.C2_NM=='합계')].copy();d['year']=d.PRD_DE.astype(int);d=d[d.year.between(2011,2024)];d['v']=pd.to_numeric(d.DT,errors='coerce')
    for y,g in d.groupby('year'):
        g=g.assign(n=g.C1_NM.str.replace(' ',''));city=g[g.n=='부천시'].v.sum(min_count=1);gu=g[g.n!='부천시'].v.sum(min_count=1);use=Z.loc[y,col]
        print(t,y,'시 행',city,'구 합',gu,'구 행(값 있음)',int(g[g.n!='부천시'].v.notna().sum()),'사용값',use,'시 행' if use==city else '구 합' if use==gu else '둘 다 아님')
