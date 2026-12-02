import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiment import ROOT,top
from full_history_experiment import evaluate
from neural_models import pack

class AttributeTower(nn.Module):
    def __init__(self,n,semantic,categories,attributes=False,sequence=False):
        super().__init__();self.attributes=attributes;self.sequence=sequence
        self.ids=nn.Embedding(n+1,32,padding_idx=0)
        self.semantic=nn.Embedding.from_pretrained(torch.tensor(np.vstack([np.zeros((1,384),np.float32),semantic])),freeze=True,padding_idx=0)
        self.register_buffer('categories',torch.tensor(np.r_[0,categories+1]))
        self.category=nn.Embedding(int(categories.max())+2,32,padding_idx=0)
        self.text_projection=nn.Linear(384,32,bias=False);self.projection=nn.Linear(32,32,bias=False)
        self.gru=nn.GRU(32,32,batch_first=True)
    def item(self,ids):
        x=self.ids(ids)
        if self.attributes:x=x+self.text_projection(self.semantic(ids))+self.category(self.categories[ids])
        return F.normalize(self.projection(x),dim=-1)
    def forward(self,seq,days):
        mask=seq.ne(0);x=self.item(seq)
        if self.sequence:
            x,_=self.gru(x);length=mask.sum(1);out=x[torch.arange(len(seq)),(length-1).clamp_min(0)]*length.ne(0)[:,None]
        else:
            w=torch.exp(-days/30)*mask;out=(x*w[:,:,None]).sum(1)/w.sum(1,keepdim=True).clamp_min(1e-8)
        return F.normalize(out,dim=-1)

def tensors(rows):
    seq=pack([r['sequence'] for r in rows],50);days=torch.zeros_like(seq,dtype=torch.float32)
    for i,r in enumerate(rows):
        if r['days']:days[i,:len(r['days'])]=torch.tensor(r['days'])
    return seq,days

def run_neural(sets,articles,out):
    torch.set_num_threads(4);torch.manual_seed(42)
    e=np.load(ROOT/'semantic_results/sbert.npy');e=np.pad(e,((0,len(articles)-len(e)),(0,0)))
    categories=np.unique(articles.product_type_name,return_inverse=True)[1]
    rows=[];targets=[]
    for split in ['train1','train2','train3','train4']:
        for r in sets[split]:
            if r['sequence']:
                for item in sorted(r['truth']):rows.append(r);targets.append(item+1)
    seq,days=tensors(rows);target=torch.tensor(targets);results={}
    query_lookup={};query_ids=[]
    for r in rows:
        key=(r['user'],r['cutoff'])
        if key not in query_lookup:query_lookup[key]=len(query_lookup)
        query_ids.append(query_lookup[key])
    query_ids=torch.tensor(query_ids)
    for name,attr,gru in [('id_tower',False,False),('attribute_tower',True,False),('attribute_gru',True,True)]:
        torch.manual_seed(42);model=AttributeTower(len(articles),e,categories,attr,gru)
        opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.002);losses=[]
        for epoch in range(4):
            losses_epoch=[];model.train()
            for ix in torch.randperm(len(seq)).split(128):
                user=model(seq[ix],days[ix]);item=model.item(target[ix]);score=user@item.T/.1
                dup=target[ix,None].eq(target[ix][None,:]) | query_ids[ix,None].eq(query_ids[ix][None,:]);dup.fill_diagonal_(False);score=score.masked_fill(dup,-1e9)
                loss=F.cross_entropy(score,torch.arange(len(ix)));opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses_epoch.append(loss.item())
            losses.append(float(np.mean(losses_epoch)));print(name,epoch,losses[-1],flush=True)
        torch.save({k:v for k,v in model.state_dict().items() if k!='semantic.weight'},out/(name+'.pt'))
        model.eval();result={'loss':losses,'training_pairs':len(rows),'results':{}}
        with torch.no_grad():
            catalog=model.item(torch.arange(1,len(articles)+1)).T.contiguous()
            for split in ['validation','development_test']:
                sq,dt=tensors(sets[split]);users=model(sq,dt);values=[];rerank=[]
                for i,r in enumerate(sets[split]):
                    scores=(users[i]@catalog).numpy()
                    recall=top(scores,100) if r['sequence'] else r['popular'][:100]
                    values.append(evaluate(recall,r['truth']))
                    rerank.append(evaluate(r['ids'][top(scores[r['ids']],len(r['ids']))],r['truth']) if r['sequence'] else evaluate(r['ids'][top(r['features'][:,0],len(r['ids']))],r['truth']))
                result['results'][split]={'retrieval100':{k:float(np.mean([v[k] for v in values])) for k in ['recall','ndcg10','map12']},'fixed_pool_rescoring':{k:float(np.mean([v[k] for v in rerank])) for k in ['ndcg10','map12']}}
        results[name]=result
    return {'models':results,'scope':'Attribute and GRU user towers; full-catalog retrieval and dot-product rescoring, not a trained target-attention precision ranker. Cold users use popular fallback. Four epochs per model.'}
