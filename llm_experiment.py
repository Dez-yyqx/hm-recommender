"""Pointwise conditional label likelihood. Not listwise and not calibrated CTR."""
import sys,os,json,time,pickle
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.append(str(ROOT/'llm_deps'))
os.environ['HF_HOME']=str(ROOT/'hf_cache')
import numpy as np
import torch
from catboost import CatBoostClassifier
from experiment import metrics,top

def run():
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(4)
    model_id='HuggingFaceTB/SmolLM2-135M-Instruct'
    tokenizer=AutoTokenizer.from_pretrained(model_id)
    model=AutoModelForCausalLM.from_pretrained(model_id,torch_dtype=torch.float32).eval()
    articles,_,sets,_=pickle.loads((ROOT/'advanced_results/dataset.pkl').read_bytes())
    base=CatBoostClassifier();base.load_model(str(ROOT/'results/ranker.cbm'))
    def title(i):
        a=articles.iloc[i]
        return f'{a.product_type_name}; {a.colour_group_name}; {a.department_name}'
    def likelihood(prefix,label):
        prompt=tokenizer.encode(prefix,add_special_tokens=False)
        suffix=tokenizer.encode(label,add_special_tokens=False)
        ids=torch.tensor([prompt+suffix])
        with torch.no_grad(): logits=model(ids).logits[0].log_softmax(-1)
        return float(sum(logits[len(prompt)+j-1,t] for j,t in enumerate(suffix)))
    report={'model':model_id,'method':'pointwise conditional Yes/No sequence likelihood','users_per_split':20,'candidate_k':10,'results':{}}
    for split in ['validation','test']:
        values=[]
        for row in sets[split][:20]:
            start=time.time();scores=base.predict_proba(row['features'])[:,1];items=row['cand'][top(scores,10)]
            history='; '.join(title(i) for i in row['hist'][-5:]) or 'No purchase history'
            llm=[]
            for i in items:
                prompt=tokenizer.apply_chat_template([{'role':'user','content':f'Purchase history: {history}\nCandidate: {title(i)}\nIs this candidate relevant? Answer Yes or No only.'}],tokenize=False,add_generation_prompt=True)
                yes=likelihood(prompt,'Yes');no=likelihood(prompt,'No');llm.append(yes-no)
            reranked=items[top(np.array(llm),10)]
            values.append({'user':row['user'],'baseline_ndcg10':metrics(items,row['truth'])[1],'llm_ndcg10':metrics(reranked,row['truth'])[1],'seconds':time.time()-start})
            print(split,len(values),values[-1],flush=True)
        report['results'][split]=values
    report['selected_on_validation']='llm' if np.mean([v['llm_ndcg10']-v['baseline_ndcg10'] for v in report['results']['validation']])>0 else 'baseline'
    (ROOT/'advanced_results/llm_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__=='__main__':run()
