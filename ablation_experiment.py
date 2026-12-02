"""Fixed candidate, data, training budget; remove feature groups and retrain."""
import json,pickle,time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from experiment import ROOT,top,metrics

def main():
    start=time.time();out=ROOT/'ablation_results';out.mkdir(exist_ok=True)
    sets=pickle.loads((ROOT/'semantic_results/samples.pkl').read_bytes())
    training=sets['train1']+sets['train2'];x=np.concatenate([r['features'] for r in training])
    y=np.concatenate([[int(i in r['truth']) for i in r['ids']] for r in training])
    groups={'full':list(range(16)),'no_semantics':list(range(13)), 'no_repeat_features':[i for i in range(16) if i not in [4,5,10,11]],'no_recent_popularity':[i for i in range(16) if i not in [8,9,12]],'no_cf_feature':[i for i in range(16) if i!=1]}
    rows={s:[] for s in ['validation','development_test']}
    predictions={s:{} for s in rows}
    for name,cols in groups.items():
        print('training',name,flush=True)
        m=CatBoostClassifier(iterations=220,depth=6,learning_rate=.08,random_seed=42,thread_count=4,verbose=False,allow_writing_files=False)
        m.fit(x[:,cols],y);m.save_model(str(out/(name+'.cbm')))
        for split in rows:
            values=[]
            for r in sets[split]:
                items=r['candidates']['semantic10'];ix=np.searchsorted(r['ids'],items)
                score=m.predict_proba(r['features'][ix][:,cols])[:,1]
                values.append(metrics(items[top(score,100)],r['truth'])[1])
            predictions[split][name]=values
    rng=np.random.default_rng(42);summary={}
    for split,values in predictions.items():
        df=pd.DataFrame(values);df.to_csv(out/(split+'_scores.csv'),index=False)
        summary[split]={}
        for name in groups:
            delta=(df.full-df[name]).to_numpy()
            summary[split][name]={'ndcg10':float(df[name].mean()),'full_minus_removed':float(delta.mean()),'ci95':np.percentile([rng.choice(delta,len(delta),replace=True).mean() for _ in range(2000)],[2.5,97.5]).tolist()}
    (out/'metrics.json').write_text(json.dumps(dict(groups=groups,results=summary,seconds=time.time()-start,protocol='fixed semantic10 candidates; retrain each ablation; development reference, not untouched test'),indent=2),encoding='utf-8')
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
