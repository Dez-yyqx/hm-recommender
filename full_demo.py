"""Load the selected model and replay a past request without reading its labels."""
import argparse,json,pickle
import pandas as pd
from catboost import CatBoostClassifier,CatBoostRanker
from experiment import ROOT,top

def main():
    p=argparse.ArgumentParser();p.add_argument('--user-index',type=int,default=0);args=p.parse_args()
    folder=ROOT/'full_results';r=json.loads((folder/'metrics.json').read_text());name=r['selected_model'];k=r['selected_budget']
    row=pickle.loads((folder/'samples.pkl').read_bytes())['development_test'][args.user_index]
    m=CatBoostClassifier() if name=='classifier' else CatBoostRanker();m.load_model(str(folder/(name+'.cbm')))
    score=m.predict_proba(row['features'][:k])[:,1] if name=='classifier' else m.predict(row['features'][:k])
    articles=pd.read_csv(ROOT/'articles.csv',encoding='gb18030',dtype=str).fillna('')
    missing=json.loads((folder/'catalog_missing.json').read_text())
    articles=pd.concat([articles,pd.DataFrame([dict(article_id=i) for i in missing])],ignore_index=True).fillna('')
    ids=row['ids'][:k][top(score,12)]
    print(json.dumps(dict(as_of=row['cutoff'],model=name,budget=k,cold_group=row['cold'],recommendations=articles.iloc[ids][['article_id','prod_name']].to_dict('records')),ensure_ascii=True,indent=2))
if __name__=='__main__':main()
