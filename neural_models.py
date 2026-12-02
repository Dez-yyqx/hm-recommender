import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def pack(histories, length=30):
    a=torch.zeros(len(histories),length,dtype=torch.long)
    for i,h in enumerate(histories):
        h=h[-length:]
        if len(h): a[i,:len(h)]=torch.tensor(h)+1
    return a

class Retrieval(nn.Module):
    """Shared item space trained jointly; K=1 mean tower, K>1 capsule variant."""
    def __init__(self,n,dim=32,k=1):
        super().__init__();self.k=k
        self.item=nn.Embedding(n+1,dim,padding_idx=0)
        self.project=nn.Linear(dim,dim)
        self.routes=nn.Parameter(torch.randn(k,dim,dim)*.05)
    def items(self,ids): return F.normalize(self.project(self.item(ids)),dim=-1)
    def forward(self,seq):
        x=self.items(seq);mask=seq.ne(0).float()
        if self.k==1:
            return F.normalize((x*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1),dim=-1)[:,None,:]
        u=torch.einsum('bld,kde->blke',x,self.routes)
        b=torch.zeros(u.shape[:3],device=u.device)
        for _ in range(3):
            c=b.softmax(-1)*mask[:,:,None]
            s=torch.einsum('blk,blkd->bkd',c,u)
            norm=s.norm(dim=-1,keepdim=True)
            v=s*norm/(1+norm.square())
            b=b+torch.einsum('blkd,bkd->blk',u,v)
        return F.normalize(v,dim=-1)

class SequenceRanker(nn.Module):
    def __init__(self,n,dim=32,use_gru=True):
        super().__init__();self.use_gru=use_gru
        self.item=nn.Embedding(n+1,dim,padding_idx=0)
        self.gru=nn.GRU(dim,dim,batch_first=True)
        self.attn=nn.Sequential(nn.Linear(dim*4,32),nn.ReLU(),nn.Linear(32,1))
        self.head=nn.Sequential(nn.Linear(dim*2+8,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,seq,candidates,features):
        x=self.item(seq);mask=seq.ne(0)
        if self.use_gru: x,_=self.gru(x)
        q=self.item(candidates);h=x[:,None,:,:].expand(-1,q.shape[1],-1,-1)
        query=q[:,:,None,:].expand_as(h)
        logits=self.attn(torch.cat([query,h,query-h,query*h],-1)).squeeze(-1)
        weights=logits.masked_fill(~mask[:,None,:],-1e9).softmax(-1)*mask[:,None,:]
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)
        rep=(weights[:,:,:,None]*h).sum(2)
        return self.head(torch.cat([rep,q,features],-1)).squeeze(-1)

def dpp(sim,scores,k=10,strength=2.):
    n=len(scores);k=min(k,n)
    if not k:return []
    q=np.exp(strength*(scores-np.max(scores)))
    kernel=sim*np.outer(q,q)+np.eye(n)*1e-8
    residual=np.diag(kernel).copy();cis=np.zeros((k,n));chosen=[]
    for t in range(k):
        j=int(np.argmax(residual))
        if residual[j]<=1e-12: break
        chosen.append(j)
        cis[t]=(kernel[j]-cis[:t,j]@cis[:t])/np.sqrt(residual[j])
        residual=np.maximum(residual-cis[t]**2,0);residual[chosen]=-np.inf
    if len(chosen)<k:chosen.extend(i for i in np.argsort(-scores) if i not in chosen)
    return chosen[:k]
