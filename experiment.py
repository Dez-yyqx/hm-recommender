"""CPU recommendation benchmark. Run: python experiment.py
Uses all recent transactions for statistics; deterministic sampled label users for evaluation.
"""
from pathlib import Path
import json, time, hashlib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
SEED = 42
N_USERS = 600
K = 100

def top(scores, k):
    k = min(k, len(scores))
    if k <= 0: return np.array([], dtype=int)
    ids = np.argpartition(scores, -k)[-k:]
    return ids[np.lexsort((ids, -scores[ids]))]

def metrics(items, truth):
    hits = np.array([int(i in truth) for i in items[:10]])
    recall = len(set(items) & truth) / len(truth)
    dcg = (hits / np.log2(np.arange(len(hits)) + 2)).sum()
    ideal = (1 / np.log2(np.arange(min(10, len(truth))) + 2)).sum()
    return recall, dcg / ideal

def load():
    cache = OUT / 'recent.pkl'
    if cache.exists(): return pd.read_pickle(cache)
    chunks = []
    for n, chunk in enumerate(pd.read_csv(ROOT/'transactions_train.csv', usecols=['t_dat','customer_id','article_id'], dtype=str, chunksize=500000)):
        chunks.append(chunk[chunk.t_dat >= '2020-06-01'])
        if n % 10 == 0: print('read rows', (n+1)*500000, flush=True)
    data = pd.concat(chunks, ignore_index=True)
    data.to_pickle(cache)
    return data

def build(data, cutoff, nitems):
    history = data[data.t_dat < cutoff].copy()
    assert history.t_dat.max() < cutoff
    # Binary user-item co-occurrence; cap each user's distinct recent history.
    history = history.sort_values('t_dat', kind='stable')
    pairs = history.drop_duplicates(['customer_id','iid'], keep='last').groupby('customer_id', sort=False).tail(30)
    users = pd.factorize(pairs.customer_id)[0]
    x = sparse.csr_matrix((np.ones(len(pairs), dtype=np.float32), (users, pairs.iid)), shape=(users.max()+1,nitems))
    counts = np.asarray(x.sum(0)).ravel()
    xn = x @ sparse.diags(1/np.sqrt(np.maximum(counts,1)))
    rows=[]
    for start in range(0,nitems,1000):
        block=(xn[:,start:start+1000].T@xn).tocsr()
        for r in range(block.shape[0]):
            lo,hi=block.indptr[r:r+2]
            vals=block.data[lo:hi]; cols=block.indices[lo:hi]
            vals[cols==start+r]=0
            if len(vals)>60:
                keep=top(vals,60); mask=np.ones(len(vals),bool); mask[keep]=False; vals[mask]=0
        block.eliminate_zeros(); rows.append(block)
    cf=sparse.vstack(rows).tocsr()
    recent=history[history.t_dat >= str(pd.Timestamp(cutoff)-pd.Timedelta(days=14))[:10]]
    pop=np.bincount(recent.iid,minlength=nitems).astype(float)
    seq=pairs.groupby('customer_id',sort=False).iid.apply(list).to_dict()
    return cf,pop,seq

def run():
    started=time.time()
    articles=pd.read_csv(ROOT/'articles.csv',dtype=str,encoding='gb18030').fillna('')
    ids=articles.article_id.tolist(); lookup={a:i for i,a in enumerate(ids)}
    cats=articles.product_type_name.to_numpy()
    text=articles[['product_type_name','colour_group_name','department_name','detail_desc']].agg(' '.join,axis=1)
    vectorizer=TfidfVectorizer(max_features=12000, min_df=2, dtype=np.float32)
    embeddings=vectorizer.fit_transform(text)
    # Static catalog is assumed available; this is not a measured new-item launch experiment.
    data=load(); data['iid']=data.article_id.map(lookup)
    assert data.iid.notna().all()
    data.iid=data.iid.astype(int)
    reports={}; records={}; train_x=[]; train_y=[]; model=None
    for split,cutoff in [('train','2020-09-02'),('validation','2020-09-09'),('test','2020-09-16')]:
        print('building',split,flush=True)
        cf,pop,seq=build(data,cutoff,len(ids))
        end=str(pd.Timestamp(cutoff)+pd.Timedelta(days=7))[:10]
        labels=data[(data.t_dat>=cutoff)&(data.t_dat<end)].groupby('customer_id').iid.apply(set)
        selected=sorted(labels.index,key=lambda u:hashlib.sha256((str(SEED)+u).encode()).hexdigest())[:N_USERS]
        result={name:[] for name in ['popular','itemcf','content','fusion','ranker','mmr_01','mmr_03']}
        details=[]
        for number,user in enumerate(selected):
            tick=time.perf_counter(); hist=seq.get(user,[]); truth=labels[user]
            cfscore=np.asarray(cf[hist].sum(0)).ravel() if hist else np.zeros(len(ids))
            sem=np.asarray((embeddings@normalize(sparse.csr_matrix(embeddings[hist].mean(0))).T).toarray()).ravel() if hist else np.zeros(len(ids))
            lists=[top(pop,K),top(cfscore,K) if hist else top(pop,K),top(sem,K) if hist else top(pop,K)]
            rrf=np.zeros(len(ids))
            for w,items in zip([.2,.5,.3],lists): rrf[items]+=w/(60+np.arange(1,len(items)+1))
            candidates=top(rrf,K)
            recent_set=set(hist[-5:]); hist_set=set(hist)
            features=np.array([[np.log1p(pop[i]),cfscore[i],sem[i],rrf[i],int(i in hist_set),int(i in recent_set),len(hist),sum(cats[j]==cats[i] for j in hist)/max(len(hist),1)] for i in candidates],dtype=float)
            if split=='train':
                train_x.extend(features);train_y.extend([int(i in truth) for i in candidates]);continue
            score=model.predict_proba(features)[:,1]
            order=top(score,len(score)); ranked=candidates[order]
            outputs=dict(zip(['popular','itemcf','content'],lists));outputs['fusion']=candidates;outputs['ranker']=ranked
            for penalty in [.1,.3]:
                pool=order[:30]; sim=(embeddings[candidates[pool]]@embeddings[candidates[pool]].T).toarray()
                rel=score[pool]; rel=(rel-rel.min())/(np.ptp(rel)+1e-9)
                chosen=[]
                for _ in range(min(10,len(pool))):
                    adjusted=(1-penalty)*rel-penalty*(sim[:,chosen].max(1) if chosen else 0)
                    adjusted[chosen]=-np.inf;chosen.append(int(np.argmax(adjusted)))
                outputs['mmr_'+str(penalty).replace('.','')]=candidates[pool[chosen]]
            row={'user':user,'history_length':len(hist),'truth_size':len(truth)}
            for name,items in outputs.items():
                recall,ndcg=metrics(items,truth)
                catcov=len(set(cats[items[:10]]))/max(len(items[:10]),1)
                result[name].append([recall,ndcg,catcov]);row[name+'_ndcg10']=ndcg
            row['latency_ms']=(time.perf_counter()-tick)*1000
            details.append(row)
            if number%100==0: print(split,number,flush=True)
        if split=='train':
            model=CatBoostClassifier(iterations=180,depth=6,learning_rate=.08,loss_function='Logloss',random_seed=SEED,thread_count=4,verbose=False,allow_writing_files=False)
            model.fit(np.array(train_x),np.array(train_y));model.save_model(str(OUT/'ranker.cbm'))
            reports['training']={'samples':len(train_y),'positives':int(sum(train_y))}
        else:
            reports[split]={name:dict(zip(['recall_at_output_k','ndcg10','category_ratio10'],np.mean(values,axis=0).tolist())) for name,values in result.items()}
            records[split]=details
            pd.DataFrame(details).to_csv(OUT/f'{split}_users.csv',index=False)
    best=max(['ranker','mmr_01','mmr_03'],key=lambda n:reports['validation'][n]['ndcg10'])
    test=pd.DataFrame(records['test']);delta=(test[best+'_ndcg10']-test.fusion_ndcg10).to_numpy();rng=np.random.default_rng(SEED)
    #Bootstrap 置信区间：在测试集上，计算最佳策略相对于基础融合策略（fusion）的 NDCG 提升量（delta）。通过 1000 次有放回抽样（Bootstrap），计算提升量的 95% 置信区间（CI）。如果 CI 不包含 0，说明提升在统计上是显著的。
    ci=np.percentile([rng.choice(delta,len(delta),replace=True).mean() for _ in range(1000)],[2.5,97.5]).tolist()
    reports.update(selected_on_validation=best,test_ndcg_gain_vs_fusion_ci95=ci,seconds=time.time()-started,seed=SEED,users_per_split=N_USERS,history_start='2020-06-01',candidate_k=K,latency_ms_p50_p95=np.percentile(test.latency_ms,[50,95]).tolist())
    (OUT/'metrics.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(reports,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__': run()
