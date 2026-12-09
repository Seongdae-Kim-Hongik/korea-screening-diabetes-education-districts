"""Robustness judgement (rules fixed before fitting). Usage: python3 -I 07_judge.py <project folder>. Run once, after the kit summary (요약/) exists.
Lagged (lagN_), Spatial+ (sp_) and alternative education-definition columns are mapped back to the original hypothesis variable so that all 43 alternatives are counted. No rounding; counts are compared as integers."""
import csv,json,os,sys
EDU='university_graduate_share';EDEF={'T_edu_incl_enrolled':'university_level_share_incl_enrolled','T_edu_each':'university_graduate_share_each','T_edu_fixed2015':'university_graduate_share_fixed2015'}
KH=['K_KH_II','K_KH_III','K_KH_IV'];EM=['T_edu_removed','T_edu_incl_enrolled','T_edu_each','T_edu_fixed2015','T_edu_2015_2020'];NALT=43
def rd(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sgn(x):return (x>0)-(x<0)
def cred(x):return x['lo']>0 or x['hi']<0
def col(i,v):
    if i.startswith('A_lag'):return f'lag{i[5]}_{v}'
    if i=='A_spatial_plus':return f'sp_{v}'
    if v==EDU and i in EDEF:return EDEF[i]
    if v==EDU and i=='T_edu_removed':return None
    return v
def grade(k,n=NALT):
    assert type(k) is int and n==NALT and 0<=k<=n
    return '강건' if 100*k>=95*n else '대체로 강건' if 100*k>=75*n else '민감'
def judge(X,alts,hyp,main='S1_main'):   # X[id][variable]={mean,lo,hi}. Stops with KeyError or AssertionError if a model or variable is missing
    assert len(alts)==len(set(alts))==NALT
    out=[]
    for v in hyp:
        m=X[main][v];s=sgn(m['mean']);keep=lambda i:cred(X[i][col(i,v)]) and sgn(X[i][col(i,v)]['mean'])==s
        k=sum(1 for i in alts if keep(i));kh=[i for i in KH if not keep(i)];em=[i for i in EM if col(i,v) and not keep(i)];e=[] if keep('A_E_sex') else ['A_E_sex'];c=cred(m)
        out.append(dict(variable=v,main_mean=m['mean'],main_lo=m['lo'],main_hi=m['hi'],main_credible=int(c),k_same_credible=k,n_alternatives=NALT,
            grade=grade(k) if c else '뚜렷한 연관 없음',KH_flag=('시공간 구조에 따라 달라짐: '+','.join(kh)) if c and kh else '',E_edu_flag=('E/교육에 따라 달라짐: '+','.join(e+em)) if c and e+em else '',
            alternatives_not_kept=','.join(i for i in alts if not keep(i)) if c else ''))
    return out
def main(root):
    C=json.load(open(f'{root}/config.json',encoding='utf-8'));assert os.path.isdir(f'{root}/요약'),'키트 집계가 먼저'
    assert not os.path.exists(f'{root}/요약_판정'),'이미 판정함'
    M=rd(f'{root}/목록/고정_모형.csv');alts=[m['id'] for m in M if m['group']=='대안43'];ids=['S1_main']+alts+KH+EM
    X={i:{r['variable']:{k:float(r[k]) for k in('mean','lo','hi')} for r in rd(f'{root}/결과/{i}/fixed.csv')} for i in dict.fromkeys(ids)}
    R=judge(X,alts,C['hyp_vars']);assert len(R)==10
    os.mkdir(f'{root}/요약_판정')
    with open(f'{root}/요약_판정/판정.csv','x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(R[0]));w.writeheader();w.writerows(R)
    print('판정 저장: 가설 변수',len(R),'| 대안',len(alts),'(값은 출력하지 않음)')
if __name__=='__main__':main(os.path.abspath(sys.argv[1]))
