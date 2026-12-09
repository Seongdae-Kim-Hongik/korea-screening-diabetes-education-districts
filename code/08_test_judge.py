import importlib.util,os,csv,copy
H=os.path.dirname(os.path.abspath(__file__));s=importlib.util.spec_from_file_location('j',f'{H}/07_judge.py');j=importlib.util.module_from_spec(s);s.loader.exec_module(j)
M=j.rd(f'{H}/../입력/models_kit.csv');alts=[m['id'] for m in M if m['group']=='대안43'];cols={m['id']:m['vars'].split(';') for m in M};hyp=cols['S1_main'][:10]
good=dict(mean=.1,lo=.05,hi=.15);null=dict(mean=.1,lo=0.0,hi=.2);opp=dict(mean=-.1,lo=-.15,hi=-.05)
X={i:{v:dict(good) for v in cols[i]} for i in ['S1_main']+alts+j.KH+j.EM}   # uses the column names of the real model list
n=0
def ok(c,t):
    global n;assert c,t;n+=1;print('통과',t)
R=j.judge(X,alts,hyp);ok(all(r['k_same_credible']==43 and r['grade']=='강건' and not r['KH_flag'] and not r['E_edu_flag'] for r in R),'정상: 실제 열 이름으로 10개 변수 모두 43/43')
plain=[a for a in alts if a!='A_E_sex']
def brk(v,k,w=null):
    Y=copy.deepcopy(X)
    for a in plain[:43-k]:Y[a][j.col(a,v)]=dict(w)
    return {r['variable']:r for r in j.judge(Y,alts,hyp)}[v]
for k,g in((41,'강건'),(40,'대체로 강건'),(33,'대체로 강건'),(32,'민감')):r=brk('walking_rate',k);ok(r['k_same_credible']==k and r['grade']==g,f'경계 k={k} → {g}')
ok(brk('walking_rate',40,opp)['k_same_credible']==40,'방향이 반대인 credible은 세지 않음')
for i in('A_lag1','A_lag2','A_spatial_plus'):
    Y=copy.deepcopy(X);Y[i][j.col(i,j.EDU)]=dict(null);r={x['variable']:x for x in j.judge(Y,alts,hyp)};ok(r[j.EDU]['k_same_credible']==42 and r['walking_rate']['k_same_credible']==43,f'{i} 이름 대응')
Y=copy.deepcopy(X);Y['S1_main']['walking_rate']=dict(null);ok(j.judge(Y,alts,hyp)[0]['grade']=='뚜렷한 연관 없음','주모형 구간이 0에 닿으면 연관 없음')
for k in j.KH:
    Y=copy.deepcopy(X);Y[k]['walking_rate']=dict(opp);ok(k in j.judge(Y,alts,hyp)[0]['KH_flag'],k+' 표시')
Y=copy.deepcopy(X);Y['A_E_sex']['walking_rate']=dict(null);Y['T_edu_removed']['obesity_rate']=dict(null);Y['T_edu_each']['university_graduate_share_each']=dict(null);r={x['variable']:x for x in j.judge(Y,alts,hyp)}
ok('A_E_sex' in r['walking_rate']['E_edu_flag'] and 'T_edu_removed' in r['obesity_rate']['E_edu_flag'] and r[j.EDU]['E_edu_flag'].endswith(': T_edu_each'),'E·교육 표시')
for t,f in(('대안 모형 빠짐',lambda Y:Y.pop('A_drop_year_2011')),('KH 빠짐',lambda Y:Y.pop('K_KH_IV')),('시차 열 빠짐',lambda Y:Y['A_lag1'].pop('lag1_walking_rate'))):
    Y=copy.deepcopy(X);f(Y)
    try:j.judge(Y,alts,hyp);ok(False,t)
    except KeyError:ok(True,t+' → 멈춤')
try:j.judge(X,alts[:-1],hyp);e=False
except AssertionError:e=True
ok(e,'대안 목록이 42개 → 멈춤');print('전체 통과',n)
