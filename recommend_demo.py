"""Replay a saved test request, without consulting its future labels.
python recommend_demo.py --user-index 0 --model gru_attention
"""
import argparse,pickle,json
import numpy as np
import torch
from catboost import CatBoostClassifier
from experiment import ROOT,top
from neural_models import SequenceRanker,pack,dpp

def main():
    torch.set_num_threads(4)
    p=argparse.ArgumentParser();p.add_argument('--user-index',type=int,default=0)
    p.add_argument('--model',choices=['catboost','target_attention','gru_attention','dpp'],default='catboost');args=p.parse_args()
    folder=ROOT/'advanced_results'
    articles,emb,sets,_=pickle.loads((folder/'dataset.pkl').read_bytes())
    row=sets['test'][args.user_index];cand=row['cand'];features=row['features']
    if args.model in ['catboost','dpp']:
        m=CatBoostClassifier();m.load_model(str(ROOT/'results/ranker.cbm'));scores=m.predict_proba(features)[:,1]
    else:
        m=SequenceRanker(len(articles),use_gru=args.model=='gru_attention')
        m.load_state_dict(torch.load(folder/(args.model+'.pt'),weights_only=True));m.eval()
        scaling=np.load(folder/'feature_scaling.npz')
        with torch.no_grad():scores=m(pack([row['hist']]),torch.tensor(cand+1)[None],torch.tensor((features-scaling['mean'])/scaling['std'])[None])[0].numpy()
    order=top(scores,30)
    if args.model=='dpp':order=order[dpp((emb[cand[order]]@emb[cand[order]].T).toarray(),scores[order],strength=4)]
    print(json.dumps({'as_of':'2020-09-16','model':args.model,'recommendations':articles.iloc[cand[order[:10]]][['article_id','product_type_name','colour_group_name']].to_dict('records')},ensure_ascii=True,indent=2))

if __name__=='__main__':main()
