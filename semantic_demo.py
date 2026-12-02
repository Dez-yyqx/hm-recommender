"""Replay a historical request using validation-selected artifacts; no label reads."""
import argparse,json,pickle
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from experiment import ROOT,top

def main():
    p=argparse.ArgumentParser();p.add_argument('--user-index',type=int,default=0);args=p.parse_args()
    folder=ROOT/'semantic_results';report=json.loads((folder/'metrics.json').read_text())
    cname,mname=report['selected_on_validation'].split('__')
    row=pickle.loads((folder/'samples.pkl').read_bytes())['development_test'][args.user_index]
    items=row['candidates'][cname];indices=np.searchsorted(row['ids'],items)
    size={'original_model':8,'expanded_base':8,'behavior_features':13,'semantic_features':16}[mname]
    model=CatBoostClassifier();model.load_model(str(ROOT/'results/ranker.cbm' if mname=='original_model' else folder/(mname+'.cbm')))
    score=model.predict_proba(row['features'][indices,:size])[:,1]
    a=pd.read_csv(ROOT/'articles.csv',encoding='gb18030',dtype=str).fillna('')
    selected=items[top(score,10)]
    print(json.dumps(dict(as_of=row['cutoff'],model=report['selected_on_validation'],items=a.iloc[selected][['article_id','prod_name','product_type_name']].to_dict('records')),ensure_ascii=True,indent=2))

if __name__=='__main__':main()
