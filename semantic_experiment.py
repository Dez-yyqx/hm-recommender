import json,pickle,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from experiment import ROOT,load,build,top,metrics
OUT=ROOT/'semantic_results';OUT.mkdir(exist_ok=True)
CONFIGS={'behavior':(60,20,20,0),'semantic10':(50,20,20,10),'semantic20':(40,20,20,20)}
FEATURES=['log_pop14','cf','tfidf','rrf','purchased','recent_purchase','history_length','category_fraction','log_pop7','log_pop3','repeat_count','days_since_purchase','pop7_fraction14','semantic_mean','semantic_max','semantic_last']

def quota(lists,quotas,k=100):
    result=[];seen=set()
    for items,count in zip(lists,quotas):
        added=0
        for item in items:
            if added>=count:break
            if int(item) not in seen:result.append(int(item));seen.add(int(item));added+=1
    for item in lists[0]:
        if len(result)>=k:break
        if int(item) not in seen:result.append(int(item));seen.add(int(item))
    return np.array(result[:k])

def prepare():
    cache=OUT/'samples.pkl'
    if cache.exists():return pickle.loads(cache.read_bytes())
    a=pd.read_csv(ROOT/'articles.csv',dtype=str,encoding='gb18030').fillna('');n=len(a)
    lookup={x:i for i,x in enumerate(a.article_id)};cats=a.product_type_name.to_numpy()
    e=np.load(OUT/'sbert.npy');manifest=json.loads((OUT/'embedding_manifest.json').read_text())
    assert manifest['item_ids']==a.article_id.tolist()
    assert manifest['article_sha256']==hashlib.sha256((ROOT/'articles.csv').read_bytes()).hexdigest()
    assert e.shape==(n,384) and np.isfinite(e).all()
    assert np.allclose(np.linalg.norm(e,axis=1),1,atol=1e-4)
    tf=TfidfVectorizer(max_features=12000,min_df=2,dtype=np.float32).fit_transform(a[['product_type_name','colour_group_name','department_name','detail_desc']].agg(' '.join,axis=1))
    data=load();data['iid']=data.article_id.map(lookup).astype(int);sets={}
    for split,date,limit in [('train1','2020-08-19',3000),('train2','2020-08-26',3000),('validation','2020-09-09',1000),('development_test','2020-09-16',1000)]:
        print('prepare',split,flush=True);cf,pop,seq=build(data,date,n)
        past=data[data.t_dat<date].copy();past['age']=(pd.Timestamp(date)-pd.to_datetime(past.t_dat)).dt.days
        assert past.t_dat.max()<date and (past.age>0).all()
        p7=np.bincount(past.loc[past.age<=7,'iid'],minlength=n);p3=np.bincount(past.loc[past.age<=3,'iid'],minlength=n)
        end=str(pd.Timestamp(date)+pd.Timedelta(days=7))[:10]
        labels=data[(data.t_dat>=date)&(data.t_dat<end)].groupby('customer_id').iid.apply(set)
        users=sorted(labels.index,key=lambda u:hashlib.sha256(('42'+u).encode()).hexdigest())[:limit]
        recent={u:g for u,g in past[past.customer_id.isin(users)].groupby('customer_id')}
        queries=[]
        for user in users:
            g=recent.get(user);v=np.zeros(e.shape[1],np.float32)
            if g is not None:
                weights=np.exp(-g.age.to_numpy()/14);v=(e[g.iid.to_numpy()]*weights[:,None]).sum(0);v=v/(np.linalg.norm(v)+1e-9)
            queries.append(v)
        rows=[]
        for start in range(0,len(users),64):
            sims=np.asarray(queries[start:start+64],np.float32)@e.T
            for offset,user in enumerate(users[start:start+64]):
                hist=seq.get(user,[]);g=recent.get(user);ss=sims[offset]
                cs=np.asarray(cf[hist].sum(0)).ravel() if hist else np.zeros(n)
                ts=(tf@normalize(sparse.csr_matrix(tf[hist].mean(0))).T).toarray().ravel() if hist else np.zeros(n)
                original=[top(pop,100),top(cs,100) if hist else top(pop,100),top(ts,100) if hist else top(pop,100)]
                rr=np.zeros(n)
                for w,ls in zip([.2,.5,.3],original):rr[ls]+=w/(60+np.arange(1,101))
                old=top(rr,100)
                counts={} if g is None else g.groupby('iid').size().to_dict()
                ages={} if g is None else g.groupby('iid').age.min().to_dict()
                rep=sorted(counts,key=lambda i:-(np.log1p(counts[i])*np.exp(-ages[i]/14)))
                lists=[top(p7,200),rep,top(cs,100) if hist else [],top(ss,100) if hist else []]
                candidates={'original':old,**{name:quota(lists,q) for name,q in CONFIGS.items()}}
                assert all(len(c)==100 and len(set(c))==100 for c in candidates.values())
                union=np.unique(np.concatenate(list(candidates.values())))
                sm=e[union]@e[hist[-5:]].T if hist else np.zeros((len(union),1))
                feat=np.array([[np.log1p(pop[i]),cs[i],ts[i],rr[i],int(i in hist),int(i in hist[-5:]),len(hist),sum(cats[j]==cats[i] for j in hist)/max(len(hist),1),np.log1p(p7[i]),np.log1p(p3[i]),counts.get(i,0),ages.get(i,999),p7[i]/max(pop[i],1),ss[i],sm[j].max(),sm[j,-1]] for j,i in enumerate(union)],np.float32)
                rows.append(dict(user=user,cutoff=date,histlen=len(hist),truth=labels[user],ids=union,features=feat,candidates=candidates))
            if start%640==0:print(split,start,flush=True)
        sets[split]=rows
    cache.write_bytes(pickle.dumps(sets));return sets

def run():
    start=time.time();sets=prepare();training=sets['train1']+sets['train2'];x=np.concatenate([r['features'] for r in training]);y=np.concatenate([[int(i in r['truth']) for i in r['ids']] for r in training])
    assert np.isfinite(x).all() and 0<y.sum()<len(y)
    models={};trainstats={'users_windows':len(training),'rows':len(y),'positives':int(y.sum()),'features':FEATURES}
    for name,size in [('expanded_base',8),('behavior_features',13),('semantic_features',16)]:
        print('train',name,trainstats,flush=True)
        m=CatBoostClassifier(iterations=220,depth=6,learning_rate=.08,random_seed=42,thread_count=4,verbose=False,allow_writing_files=False)
        m.fit(x[:,:size],y);m.save_model(str(OUT/(name+'.cbm')));models[name]=(m,size)
    old=CatBoostClassifier();old.load_model(str(ROOT/'results/ranker.cbm'));models['original_model']=(old,8)
    report={'training':trainstats,'protocol':'validation selection; previously inspected final week is development reference, not pristine holdout','results':{}};frames={}
    for split in ['validation','development_test']:
        records=[]
        for r in sets[split]:
            row={'user':r['user'],'history_length':r['histlen']}
            base_hits=set(r['candidates']['behavior']) & r['truth']
            for route in ['semantic10','semantic20']:
                route_hits=set(r['candidates'][route]) & r['truth']
                row[route+'_added_hits']=len(route_hits-base_hits)
                row[route+'_lost_hits']=len(base_hits-route_hits)
            for cname,items in r['candidates'].items():
                row[cname+'_recall100']=metrics(items,r['truth'])[0]
                ix=np.searchsorted(r['ids'],items)
                for mname,(m,size) in models.items():
                    scores=m.predict_proba(r['features'][ix,:size])[:,1];ranked=items[top(scores,100)]
                    row[cname+'__'+mname]=metrics(ranked,r['truth'])[1]
            records.append(row)
        df=pd.DataFrame(records);df.to_csv(OUT/(split+'_users.csv'),index=False);frames[split]=df
        report['results'][split]=df.select_dtypes('number').mean().to_dict()
    choices=[k for k in report['results']['validation'] if '__' in k]
    selected=max(choices,key=lambda k:report['results']['validation'][k]);report['selected_on_validation']=selected
    rng=np.random.default_rng(42);df=frames['development_test'];effects={}
    comparisons=[(selected,'original__original_model'),('original__expanded_base','original__original_model'),('behavior__semantic_features','behavior__behavior_features'),('semantic10__semantic_features','behavior__semantic_features'),('semantic20__semantic_features','behavior__semantic_features')]
    for aa,bb in comparisons:
        delta=(df[aa]-df[bb]).to_numpy();effects[aa+' vs '+bb]={'delta':float(delta.mean()),'ci95':np.percentile([rng.choice(delta,len(delta),replace=True).mean() for _ in range(2000)],[2.5,97.5]).tolist()}
    report['effects']=effects;report['seconds']=time.time()-start
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('COMPLETE',selected,report['seconds'],flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
