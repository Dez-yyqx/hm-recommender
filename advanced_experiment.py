from pathlib import Path
import json,time,hashlib,pickle
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from scipy import sparse
from catboost import CatBoostClassifier
from experiment import load,build,top,metrics,ROOT
from neural_models import Retrieval,SequenceRanker,pack,dpp

OUT=ROOT/'advanced_results';OUT.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.manual_seed(42);rng=np.random.default_rng(42)

def prepare():
    cache=OUT/'dataset.pkl'
    if cache.exists():return pickle.loads(cache.read_bytes())
    articles=pd.read_csv(ROOT/'articles.csv',dtype=str,encoding='gb18030').fillna('')
    cats=articles.product_type_name.to_numpy();lookup={a:i for i,a in enumerate(articles.article_id)}
    data=load();data['iid']=data.article_id.map(lookup).astype(int)
    emb=TfidfVectorizer(max_features=12000,min_df=2,dtype=np.float32).fit_transform(articles[['product_type_name','colour_group_name','department_name','detail_desc']].agg(' '.join,axis=1))
    sets={}
    for split,cutoff in [('train','2020-09-02'),('validation','2020-09-09'),('test','2020-09-16')]:
        print('prepare',split,flush=True);cf,pop,seq=build(data,cutoff,len(articles))
        end=str(pd.Timestamp(cutoff)+pd.Timedelta(days=7))[:10]
        labels=data[(data.t_dat>=cutoff)&(data.t_dat<end)].groupby('customer_id').iid.apply(set)
        users=sorted(labels.index,key=lambda u:hashlib.sha256(('42'+u).encode()).hexdigest())[:600]
        rows=[]
        for u in users:
            hist=seq.get(u,[])
            cs=np.asarray(cf[hist].sum(0)).ravel() if hist else np.zeros(len(articles))
            ss=(emb@normalize(sparse.csr_matrix(emb[hist].mean(0))).T).toarray().ravel() if hist else np.zeros(len(articles))
            lists=[top(pop,100),top(cs,100) if hist else top(pop,100),top(ss,100) if hist else top(pop,100)]
            rr=np.zeros(len(articles))
            for w,ls in zip([.2,.5,.3],lists):rr[ls]+=w/(60+np.arange(1,101))
            cand=top(rr,100)
            feat=np.array([[np.log1p(pop[i]),cs[i],ss[i],rr[i],int(i in hist),int(i in hist[-5:]),len(hist),sum(cats[j]==cats[i] for j in hist)/max(len(hist),1)] for i in cand],np.float32)
            rows.append(dict(user=u,hist=hist,truth=labels[u],cand=cand,features=feat))
        sets[split]=rows
    # Neural retrieval training targets precede ranking training cutoff; strict prior-day history.
    past=data[data.t_dat<'2020-09-02'].sort_values('t_dat',kind='stable')
    examples=[]
    for user,g in past.groupby('customer_id',sort=False):
        if len(g)<2:continue
        target_day=g.t_dat.iloc[-1]; hist=g.loc[g.t_dat<target_day,'iid'].tolist()[-30:]
        if hist: examples.append((hist,int(g.iid.iloc[-1])))
        if len(examples)>=20000:break
    bundle=(articles,emb,sets,examples);cache.write_bytes(pickle.dumps(bundle));return bundle

def run():
    start=time.time();articles,emb,sets,examples=prepare();n=len(articles);log={}
    (OUT/'item_ids.json').write_text(json.dumps(articles.article_id.tolist()),encoding='utf-8')
    (OUT/'model_config.json').write_text(json.dumps(dict(seed=42,dim=32,mind_interests=4,routing_iterations=3,max_history=30,padding_id=0,real_id_offset=1,articles_sha256=hashlib.sha256((ROOT/'articles.csv').read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    seq=pack([x[0] for x in examples]);target=torch.tensor([x[1]+1 for x in examples])
    retrieval={}
    for name,k in [('two_tower',1),('mind_variant',4)]:
        model=Retrieval(n,k=k);opt=torch.optim.Adam(model.parameters(),lr=.003);losses=[]
        for epoch in range(4):
            total=[]
            for ids in torch.randperm(len(seq)).split(256):
                u=model(seq[ids]);v=model.items(target[ids]);scores=torch.einsum('bkd,nd->bkn',u,v).max(1).values/.1
                duplicates=target[ids,None].eq(target[ids][None,:]);duplicates.fill_diagonal_(False)
                scores=scores.masked_fill(duplicates,-1e9)
                loss=F.cross_entropy(scores,torch.arange(len(ids)));opt.zero_grad();loss.backward();opt.step();total.append(loss.item())
            losses.append(float(np.mean(total)));print(name,epoch,losses[-1],flush=True)
        model.eval();retrieval[name]=model;log[name]=losses;torch.save(model.state_dict(),OUT/(name+'.pt'))
    tr=sets['train'];sx=pack([r['hist'] for r in tr]);cand=torch.tensor(np.stack([r['cand']+1 for r in tr]))
    raw=np.stack([r['features'] for r in tr]);mean=raw.reshape(-1,8).mean(0);std=raw.reshape(-1,8).std(0)+1e-6
    features=torch.tensor((raw-mean)/std);labels=torch.tensor([[int(i in r['truth']) for i in r['cand']] for r in tr],dtype=torch.float32)
    rankers={}
    for name,gru in [('target_attention',False),('gru_attention',True)]:
        model=SequenceRanker(n,use_gru=gru);opt=torch.optim.Adam(model.parameters(),lr=.001);losses=[]
        for epoch in range(6):
            total=[]
            for ix in torch.randperm(len(tr)).split(16):
                score=model(sx[ix],cand[ix],features[ix]);loss=F.binary_cross_entropy_with_logits(score,labels[ix],pos_weight=torch.tensor(10.))
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();total.append(loss.item())
            losses.append(float(np.mean(total)));print(name,epoch,losses[-1],flush=True)
        model.eval();rankers[name]=model;log[name]=losses;torch.save(model.state_dict(),OUT/(name+'.pt'))
    np.savez(OUT/'feature_scaling.npz',mean=mean,std=std)
    base=CatBoostClassifier();base.load_model(str(ROOT/'results/ranker.cbm'))
    report={};details={}
    with torch.no_grad():
        vectors={name:m.items(torch.arange(1,n+1)).T.contiguous() for name,m in retrieval.items()}
        for split in ['validation','test']:
            rows=[]
            for r in sets[split]:
                s=pack([r['hist']]);c=r['cand'];out={'fusion':c}
                for name,m in retrieval.items():
                    scores=(m(s)[0]@vectors[name]).max(0).values.numpy()
                    rec=top(scores,100) if r['hist'] else c
                    out[name]=rec
                    mix=np.zeros(n);mix[c]+=.5/(60+np.arange(1,101));mix[rec]+=.5/(60+np.arange(1,101));out['fusion_'+name]=top(mix,100)
                bs=base.predict_proba(r['features'])[:,1];out['catboost']=c[top(bs,100)]
                for name,m in rankers.items():
                    scores=m(s,torch.tensor(c+1)[None],torch.tensor((r['features']-mean)/std)[None])[0].numpy();out[name]=c[top(scores,100)]
                pool=top(bs,30);sim=(emb[c[pool]]@emb[c[pool]].T).toarray()
                for strength in [1.,4.]:out['dpp_'+str(int(strength))]=c[pool[dpp(sim,bs[pool],strength=strength)]]
                row={'user':r['user'],'history_length':len(r['hist'])}
                for name,items in out.items():
                    row[name+'_recall10']=metrics(items[:10],r['truth'])[0];row[name+'_ndcg10']=metrics(items,r['truth'])[1]
                    if len(items)==100:row[name+'_recall100']=metrics(items,r['truth'])[0]
                    row[name+'_category10']=len(set(articles.product_type_name.iloc[items[:10]]))/10
                rows.append(row)
            df=pd.DataFrame(rows);df.to_csv(OUT/(split+'_users.csv'),index=False);details[split]=df;report[split]=df.select_dtypes('number').mean().to_dict()
    comparisons=[('fusion_two_tower','fusion'),('fusion_mind_variant','fusion'),('mind_variant','two_tower'),('target_attention','catboost'),('gru_attention','target_attention'),('dpp_1','catboost'),('dpp_4','catboost')]
    effects={}
    for a,b in comparisons:
        delta=(details['test'][a+'_ndcg10']-details['test'][b+'_ndcg10']).to_numpy();effects[a+' vs '+b]={'delta_ndcg10':float(delta.mean()),'ci95':np.percentile([rng.choice(delta,len(delta),replace=True).mean() for _ in range(1000)],[2.5,97.5]).tolist()}
    report.update(effects=effects,training_loss=log,retrieval_examples=len(examples),seconds=time.time()-start,selected_on_validation=max(['catboost','target_attention','gru_attention','dpp_1','dpp_4'],key=lambda x:report['validation'][x+'_ndcg10']))
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('COMPLETE',report['seconds'],flush=True)

if __name__=='__main__':run()
