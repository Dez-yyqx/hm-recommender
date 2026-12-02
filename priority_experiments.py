"""Six independent experiments, preserving frozen candidate comparisons.
CPU bounded study. Development week is not an untouched holdout.
"""
import json,pickle,time,hashlib
from collections import Counter
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from experiment import ROOT,top,load
from full_history_experiment import evaluate
OUT=ROOT/'priority_results';OUT.mkdir(exist_ok=True)
METRICS=['recall','ndcg10','map12']

def summarize(values):return {k:float(np.mean([v[k] for v in values])) for k in METRICS}
def ci(a,b):
    d=np.asarray(a)-np.asarray(b);rng=np.random.default_rng(42)
    return dict(delta=float(d.mean()),ci95=np.percentile([rng.choice(d,len(d),replace=True).mean() for _ in range(1000)],[2.5,97.5]).tolist())
def save(report):
    tmp=OUT/'metrics.tmp';tmp.write_text(json.dumps(report,indent=2),encoding='utf-8');tmp.replace(OUT/'metrics.json')

def enhance(sets):
    a=pd.read_csv(ROOT/'articles.csv',encoding='gb18030',dtype=str).fillna('');missing=json.loads((ROOT/'full_results/catalog_missing.json').read_text())
    a=pd.concat([a,pd.DataFrame([dict(article_id=i) for i in missing])],ignore_index=True).fillna('')
    attrs=[a[c].to_numpy() for c in ['product_type_name','colour_group_name','department_name']]
    history=pd.read_pickle(ROOT/'full_results/selected_full_history.pkl')
    recent_data=load();lookup={v:i for i,v in enumerate(a.article_id)};recent_data['iid']=recent_data.article_id.map(lookup).astype(int)
    for split,rows in sets.items():
        date=rows[0]['cutoff'];past=history[history.t_dat<date].copy();past['days']=(pd.Timestamp(date)-pd.to_datetime(past.t_dat)).dt.days
        available=recent_data[recent_data.t_dat<date];age=(pd.Timestamp(date)-pd.to_datetime(available.t_dat)).dt.days
        p3=np.bincount(available.loc[age<=3,'iid'],minlength=len(a));p14=np.bincount(available.loc[age<=14,'iid'],minlength=len(a))
        grouped={u:g for u,g in past.groupby('customer_id',sort=False)}
        for r in rows:
            g=grouped.get(r['user']);ids=r['ids'];extra=[]
            hist=[] if g is None else g.iid.tolist();days=[] if g is None else g.days.tolist()
            r['sequence']=hist[-50:];r['days']=days[-50:]
            counts=Counter(hist);rec={} if g is None else g.groupby('iid').days.min().to_dict()
            r['recent_repeat']=np.array(sorted([i for i in counts if rec[i]<=30],key=lambda i:-(np.log1p(counts[i])*np.exp(-rec[i]/14))),int)
            for window in [7,30,90]:
                recent=[] if g is None else g.loc[g.days<=window,'iid'].tolist()
                for attr in attrs:
                    c=Counter(attr[recent]);extra.append(np.array([c[attr[i]]/max(len(recent),1) for i in ids]))
                c=Counter(recent);extra.append(np.array([c[i] for i in ids]))
            prices=np.array([]) if g is None else g.loc[g.days<=90,'price'].to_numpy()
            med=float(np.median(prices)) if len(prices) else 0
            extra.extend([np.abs(r['features'][:,11]-med),r['features'][:,22]<2001,r['features'][:,23]<2001,r['features'][:,24]<2001])
            extra.append(np.sum(np.column_stack(extra[-3:]),axis=1))
            extra.extend([np.log1p(p3[ids]),np.log1p(p14[ids]),p3[ids]/np.maximum(p14[ids],1),np.expm1(r['features'][:,0])/np.maximum(p14[ids],1)])
            r['enhanced']=np.column_stack([r['features'],*extra]).astype(np.float32)
        print('enhanced',split,flush=True)
    return a

def recall_policy(r,k,mode):
    if mode=='old':return r['ids'][:k]
    pop=r['popular'];rep=r['recent_repeat']
    if mode=='popular' or (mode=='segmented' and r['cold']!='recent_active'):return pop[:k]
    quota=int(k*(.1 if mode=='recent10' else .2));result=[];seen=set()
    for seq,limit in [(pop,k-quota),(rep,quota),(pop,k)]:
        count=0
        for i in seq:
            if len(result)>=k or count>=limit:break
            if int(i) not in seen:result.append(int(i));seen.add(int(i));count+=1
    return np.array(result)

def training(rows,key,mode='uniform'):
    xs=[];ys=[];rng=np.random.default_rng(42)
    for r in rows:
        y=np.array([int(i in r['truth']) for i in r['ids']]);pos=np.flatnonzero(y);neg=np.flatnonzero(y==0)
        if mode=='mixed':
            hard=neg[top(r['features'][neg,0]+np.log1p(r['features'][neg,3]),min(50,len(neg)))]
            others=np.setdiff1d(neg,hard);sample=np.r_[hard,rng.choice(others,min(100-len(hard),len(others)),replace=False)]
        else:sample=rng.choice(neg,min(100,len(neg)),replace=False)
        ix=np.sort(np.r_[pos,sample]);xs.append(r[key][ix]);ys.append(y[ix])
    return np.concatenate(xs),np.concatenate(ys)

def fit(rows,key,name,mode='uniform'):
    x,y=training(rows,key,mode);print('training',name,x.shape,int(y.sum()),flush=True)
    m=CatBoostClassifier(iterations=180,depth=6,learning_rate=.08,random_seed=42,thread_count=4,verbose=False,allow_writing_files=False)
    m.fit(x,y);m.save_model(str(OUT/(name+'.cbm')));return m,dict(rows=len(y),positives=int(y.sum()),user_windows=len(rows))
def predict(m,rows,key):
    return [evaluate(r['ids'][top(m.predict_proba(r[key])[:,1],len(r['ids']))],r['truth']) for r in rows]

def main():
    started=time.time();sets=pickle.loads((ROOT/'full_results/samples.pkl').read_bytes());articles=enhance(sets)
    report={'protocol':'Six independent contrasts; validation selection; previously inspected development week; no online claims','stages':{}};save(report)
    # 1: actual new candidate retrieval, not ranking within an old pool.
    choices=['old','popular','recent10','recent20','segmented'];results={}
    for split in ['validation','development_test']:
        results[split]={}
        for k in [100,300]:
            for policy in choices:results[split][f'{policy}@{k}']=summarize([evaluate(recall_policy(r,k,policy),r['truth']) for r in sets[split]])
    selected={str(k):max(choices,key=lambda p:results['validation'][f'{p}@{k}']['recall']) for k in [100,300]}
    report['stages']['1_recall']={'results':results,'selected_on_validation':selected};save(report);print('stage1 complete',selected,flush=True)
    train=sum([sets[f'train{i}'] for i in range(1,5)],[])
    base=CatBoostClassifier();base.load_model(str(ROOT/'full_results/classifier.cbm'))
    rich,stats=fit(train,'enhanced','rich_uniform')
    predictions={s:{'baseline':predict(base,sets[s],'features'),'rich':predict(rich,sets[s],'enhanced')} for s in ['validation','development_test']}
    report['stages']['2_features']={'training':stats,'features':train[0]['enhanced'].shape[1],'results':{s:{m:summarize(v) for m,v in methods.items()} for s,methods in predictions.items()},'map_effect':ci([v['map12'] for v in predictions['development_test']['rich']],[v['map12'] for v in predictions['development_test']['baseline']])};save(report)
    mixed,stats=fit(train,'enhanced','rich_mixed','mixed')
    for s in predictions:predictions[s]['mixed']=predict(mixed,sets[s],'enhanced')
    report['stages']['3_negatives']={'training':stats,'results':{s:{m:summarize(predictions[s][m]) for m in ['rich','mixed']} for s in predictions},'map_effect':ci([v['map12'] for v in predictions['development_test']['mixed']],[v['map12'] for v in predictions['development_test']['rich']])};save(report)
    # 4: choose independently per cohort on validation only, same candidate pool.
    for s in predictions:predictions[s]['popular_order']=[evaluate(r['ids'][top(r['features'][:,0],len(r['ids']))],r['truth']) for r in sets[s]]
    gates={};cohorts=['true_cold','recovered','recent_active']
    for cohort in cohorts:
        ix=[i for i,r in enumerate(sets['validation']) if r['cold']==cohort]
        gates[cohort]=max(predictions['validation'],key=lambda name:np.mean([predictions['validation'][name][i]['map12'] for i in ix]))
    gated={s:[predictions[s][gates[r['cold']]][i] for i,r in enumerate(sets[s])] for s in predictions}
    globalbest=max(['baseline','rich','mixed'],key=lambda m:summarize(predictions['validation'][m])['map12'])
    report['stages']['4_cohorts']={'gates':gates,'global_selected':globalbest,'results':{s:{'global':summarize(predictions[s][globalbest]),'gated':summarize(gated[s])} for s in predictions},'cohort_results':{c:{'users':sum(r['cold']==c for r in sets['development_test']),'gated':summarize([v for v,r in zip(gated['development_test'],sets['development_test']) if r['cold']==c])} for c in cohorts}};save(report)
    # 5: two strictly forward historical backtests; size ablation same training weeks.
    folds={}
    for target in [3,4]:
        folds['train'+str(target)]={}
        for size in [500,2000]:
            prior=sum([sets[f'train{i}'][:size] for i in range(1,target)],[])
            model,stats=fit(prior,'enhanced',f'fold{target}_size{size}')
            folds['train'+str(target)][str(size)]={'training':stats,'evaluation':summarize(predict(model,sets[f'train{target}'],'enhanced'))}
    report['stages']['5_temporal']=folds;save(report);print('stage5 complete',flush=True)
    # 6 implemented in a separate module, sharing identical records and labels.
    from priority_neural import run_neural
    report['stages']['6_neural']=run_neural(sets,articles,OUT)
    report['seconds']=time.time()-started;save(report)
    # Private user-level effects remain outside upload package.
    pd.DataFrame({name:[v['map12'] for v in values] for name,values in predictions['development_test'].items()}).to_csv(OUT/'development_map_values.csv',index=False)
    print('ALL SIX COMPLETE',report['seconds'],flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
