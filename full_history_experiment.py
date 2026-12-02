"""Full-history recovery, recall curves, pointwise versus pairwise ranking."""
import json,pickle,time,hashlib
from collections import Counter
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier,CatBoostRanker,Pool
from threadpoolctl import threadpool_limits
from experiment import ROOT,load,build,top
OUT=ROOT/'full_results';OUT.mkdir(exist_ok=True)
BUDGETS=[100,300,500,1000]
FEATURES=['pop7','pop28','trend','cf','repeat_count','recency','semantic','hist_transactions','hist_unique','user_recency','user_age','item_mean_price','user_mean_price','price_gap','category_preference','colour_preference','department_preference','product_preference','category_pop7','item_age','user_online_fraction','category_count','repeat_rank','popular_rank','cf_rank']

def evaluate(items,truth):
    if not truth:raise ValueError('Evaluation users must have labels')
    if len(set(items))!=len(items):raise ValueError('Duplicate recommendations')
    hit=np.array([int(i in truth) for i in items])
    dcg=(hit[:10]/np.log2(np.arange(min(10,len(hit)))+2)).sum()
    ideal=sum(1/np.log2(i+2) for i in range(min(10,len(truth))))
    ap=sum(hit[i]*hit[:i+1].sum()/(i+1) for i in range(min(12,len(hit))))/min(12,len(truth))
    return {'recall':float(hit.sum()/len(truth)),'ndcg10':float(dcg/ideal),'map12':float(ap),'hit_rate':float(hit.any())}

def merge(lists,k):
    # Per-block allocations keep candidate prefixes nested across all budgets.
    result=[];seen=set();positions=[0]*len(lists)
    for _ in range((k+99)//100):
        for route,quota in enumerate([45,20,15,10,5,5]):
            added=0
            while positions[route]<len(lists[route]) and added<quota:
                i=int(lists[route][positions[route]]);positions[route]+=1
                if i not in seen:seen.add(i);result.append(i);added+=1
        if len(result)>=k:break
    for i in lists[0]:
        if len(result)>=k:break
        if int(i) not in seen:seen.add(int(i));result.append(int(i))
    return np.array(result[:k],int)

def prepare():
    cache=OUT/'samples.pkl'
    if cache.exists():return pickle.loads(cache.read_bytes())
    articles=pd.read_csv(ROOT/'articles.csv',encoding='gb18030',dtype=str).fillna('')
    original_n=len(articles);audit=OUT/'catalog_missing.json'
    if audit.exists():missing=json.loads(audit.read_text())
    else:
        known=set(articles.article_id);seen=set()
        for chunk in pd.read_csv(ROOT/'transactions_train.csv',usecols=['article_id'],dtype=str,chunksize=1000000):seen.update(chunk.article_id.unique())
        missing=sorted(seen-known);audit.write_text(json.dumps(missing),encoding='utf-8')
    if missing:articles=pd.concat([articles,pd.DataFrame([dict(article_id=i) for i in missing])],ignore_index=True).fillna('')
    n=len(articles)
    lookup={v:i for i,v in enumerate(articles.article_id)}
    attr=[articles[c].to_numpy() for c in ['product_type_name','colour_group_name','department_name','product_code']]
    customers=pd.read_csv(ROOT/'customers.csv',usecols=['customer_id','age'],dtype={'customer_id':str})
    user_age=customers.set_index('customer_id').age.fillna(-1).to_dict()
    data=load();data['iid']=data.article_id.map(lookup).astype(int)
    specs=[('train1','2020-08-05',2000),('train2','2020-08-12',2000),('train3','2020-08-19',2000),('train4','2020-08-26',2000),('validation','2020-09-09',1000),('development_test','2020-09-16',1000)]
    selections={};targets={};wanted=set()
    for split,date,count in specs:
        end=str(pd.Timestamp(date)+pd.Timedelta(days=7))[:10]
        labels=data[(data.t_dat>=date)&(data.t_dat<end)].groupby('customer_id').iid.apply(set)
        users=sorted(labels.index,key=lambda u:hashlib.sha256(('42'+u).encode()).hexdigest())[:count]
        selections[split]=users;targets[split]=labels;wanted.update(users)
    hcache=OUT/'selected_full_history.pkl'
    statcache=OUT/'global_item_stats.pkl'
    if hcache.exists() and statcache.exists():
        history=pd.read_pickle(hcache);itemstats=pickle.loads(statcache.read_bytes())
    else:
        chunks=[];itemstats={split:[np.zeros(n),np.zeros(n),np.zeros(n)] for split,_,_ in specs}
        for number,chunk in enumerate(pd.read_csv(ROOT/'transactions_train.csv',dtype={'customer_id':str,'article_id':str},chunksize=500000)):
            chunk['iid']=chunk.article_id.map(lookup).astype(int)
            for split,date,_ in specs:
                subset=chunk[chunk.t_dat<date];ii=subset.iid.to_numpy()
                itemstats[split][0]+=np.bincount(ii,weights=subset.price,minlength=n)
                itemstats[split][1]+=np.bincount(ii,minlength=n)
                days=(pd.Timestamp(date)-pd.to_datetime(subset.t_dat)).dt.days.to_numpy()
                np.maximum.at(itemstats[split][2],ii,days)
            c=chunk[chunk.customer_id.isin(wanted)].copy();chunks.append(c)
            if number%10==0:print('full scan',number,flush=True)
        history=pd.concat(chunks,ignore_index=True).sort_values('t_dat',kind='stable');history.to_pickle(hcache);statcache.write_bytes(pickle.dumps(itemstats))
    e=np.load(ROOT/'semantic_results/sbert.npy');e=np.pad(e,((0,n-original_n),(0,0)));sets={}
    for split,date,_ in specs:
        print('prepare',split,flush=True);cf,_,_=build(data,date,n)
        past=data[data.t_dat<date];days=(pd.Timestamp(date)-pd.to_datetime(past.t_dat)).dt.days
        pop7=np.bincount(past.loc[days<=7,'iid'],minlength=n);pop28=np.bincount(past.loc[days<=28,'iid'],minlength=n)
        globaltop=top(pop7,2000);catpop={}
        for i in range(n):catpop[attr[0][i]]=catpop.get(attr[0][i],0)+int(pop7[i])
        catroutes={c:np.array([i for i in globaltop if attr[0][i]==c]) for c in set(attr[0])}
        full=history[(history.t_dat<date)&history.customer_id.isin(selections[split])].copy()
        full['age_days']=(pd.Timestamp(date)-pd.to_datetime(full.t_dat)).dt.days
        assert (full.age_days>0).all()
        sums,counts_all,first_all=itemstats[split]
        prices=dict(enumerate(sums/np.maximum(counts_all,1)));first=dict(enumerate(first_all))
        grouped={u:g for u,g in full.groupby('customer_id',sort=False)};rows=[]
        for pos,u in enumerate(selections[split]):
            g=grouped.get(u);hist=[] if g is None else g.iid.tolist();recent=[] if g is None else g[g.t_dat>='2020-06-01'].iid.tolist()
            counts=Counter(hist);ages={} if g is None else g.groupby('iid').age_days.min().to_dict()
            prefs=[Counter(a[hist]) for a in attr]
            rep=sorted(counts,key=lambda i:-(np.log1p(counts[i])*np.exp(-ages[i]/90)))
            shortcounts=Counter(recent);shortrep=sorted(shortcounts,key=lambda i:-(np.log1p(shortcounts[i])*np.exp(-ages[i]/90)))
            seeds=list(dict.fromkeys(hist[::-1]))[:30];cs=np.asarray(cf[seeds].sum(0)).ravel() if seeds else np.zeros(n)
            cfitems=top(cs,1000) if seeds else np.array([],int)
            cfitems=cfitems[cs[cfitems]>0]
            category=[]
            for cat,_ in prefs[0].most_common(3):category.extend(catroutes.get(cat,[]))
            sameproduct=[]
            for product,_ in prefs[3].most_common(3):
                eligible=np.flatnonzero(attr[3]==product);sameproduct.extend(eligible[top(pop7[eligible],20)])
            if hist:
                weights=np.exp(-g.age_days.to_numpy()/30).astype(np.float32);q=(e[g.iid.to_numpy()]*weights[:,None]).sum(0);q/=max(np.linalg.norm(q),1e-8);sem=e@q;semantic=top(sem,1000)
            else:sem=np.zeros(n);semantic=[]
            routes=[globaltop,rep,cfitems,category,sameproduct,semantic]
            ids=merge(routes,1000);truncated=merge([globaltop,shortrep,cfitems,category,sameproduct,semantic],1000)
            freq=len(hist);up=0 if g is None else float(g.price.mean());online=0 if g is None else float((g.sales_channel_id==2).mean())
            ranks=[{int(i):j+1 for j,i in enumerate(route)} for route in [rep,globaltop,cfitems]]
            feat=np.array([[np.log1p(pop7[i]),np.log1p(pop28[i]),pop7[i]/max(pop28[i],1),cs[i],counts[i],ages.get(i,9999),sem[i],np.log1p(freq),np.log1p(len(counts)),min(ages.values()) if ages else 9999,user_age.get(u,-1),prices.get(i,0),up,abs(prices.get(i,0)-up),*[p[a[i]]/max(freq,1) for p,a in zip(prefs,attr)],np.log1p(catpop[attr[0][i]]),first.get(i,0),online,len(prefs[0]),*[rank.get(int(i),2001) for rank in ranks]] for i in ids],np.float32)
            rows.append(dict(user=u,cutoff=date,ids=ids,features=feat,truth=targets[split][u],cold='true_cold' if not hist else ('recovered' if not recent else 'recent_active'),truncated=truncated,popular=globaltop[:1000]))
            if pos%400==0:print(split,pos,flush=True)
        sets[split]=rows
    cache.write_bytes(pickle.dumps(sets));return sets

def run():
    started=time.time();sets=prepare();curves={};diagnosis={}
    for split in ['validation','development_test']:
        curves[split]={};diagnosis[split]=dict(Counter(r['cold'] for r in sets[split]))
        for method in ['ids','truncated','popular']:
            for k in BUDGETS:
                vals=[evaluate(r[method][:k],r['truth']) for r in sets[split]]
                curves[split][f'{method}@{k}']={key:float(np.mean([v[key] for v in vals])) for key in vals[0]}
    # Choose smallest budget attaining >=95% of validation Recall@1000.
    maximum=curves['validation']['ids@1000']['recall'];budget=next(k for k in BUDGETS if curves['validation'][f'ids@{k}']['recall']>=.95*maximum)
    rng=np.random.default_rng(42);xs=[];ys=[];groups=[];positive_total=0
    for gid,r in enumerate(sum([sets[f'train{i}'] for i in range(1,5)],[])):
        y=np.array([int(i in r['truth']) for i in r['ids'][:budget]])
        positive=np.flatnonzero(y);negative=np.flatnonzero(y==0);positive_total+=len(positive)
        ix=np.sort(np.r_[positive,rng.choice(negative,min(100,len(negative)),replace=False)])
        xs.append(r['features'][ix]);ys.append(y[ix]);groups.extend([gid]*len(ix))
    x=np.concatenate(xs);y=np.concatenate(ys);assert x.shape[1]==len(FEATURES) and np.isfinite(x).all()
    report=dict(curves=curves,cold_diagnosis=diagnosis,selected_budget=budget,training=dict(user_windows=len(xs),rows=len(y),positives=int(y.sum()),features=FEATURES,negative_sampling='all retrieved positives + up to100 sampled negatives per user-window'),ranking={})
    predictions={split:{} for split in ['validation','development_test']}
    for name in ['classifier','pairwise_ranker']:
        print('train',name,x.shape,int(y.sum()),flush=True)
        if name=='classifier':
            model=CatBoostClassifier(iterations=180,depth=6,learning_rate=.08,random_seed=42,thread_count=4,verbose=False,allow_writing_files=False);model.fit(x,y)
        else:
            model=CatBoostRanker(iterations=180,depth=6,learning_rate=.08,loss_function='PairLogit',random_seed=42,thread_count=4,verbose=False,allow_writing_files=False);model.fit(Pool(x,y,group_id=np.array(groups)))
        model.save_model(str(OUT/(name+'.cbm')))
        for split in predictions:
            values=[]
            for r in sets[split]:
                scores=model.predict_proba(r['features'][:budget])[:,1] if name=='classifier' else model.predict(r['features'][:budget])
                values.append(evaluate(r['ids'][:budget][top(scores,budget)],r['truth']))
            predictions[split][name]=values
            report['ranking'][split+'__'+name]={key:float(np.mean([v[key] for v in values])) for key in values[0]}
    report['selected_model']=max(['classifier','pairwise_ranker'],key=lambda name:report['ranking']['validation__'+name]['map12'])
    for split in predictions:
        df=pd.DataFrame({'user':[r['user'] for r in sets[split]],'cold':[r['cold'] for r in sets[split]]})
        for name,values in predictions[split].items():
            for metric in ['ndcg10','map12']:df[name+'_'+metric]=[v[metric] for v in values]
        df.to_csv(OUT/(split+'_users.csv'),index=False)
    report['seconds']=time.time()-started
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('COMPLETE',report['selected_model'],budget,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=4):run()
