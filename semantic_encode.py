"""Sentence-Transformers all-MiniLM-L6-v2: attention-mask mean pooling + L2."""
import sys,os,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.append(str(ROOT/'llm_deps'));os.environ['HF_HOME']=str(ROOT/'hf_cache');os.environ['USE_TF']='0'
import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer,AutoModel

def main():
    torch.set_num_threads(4);out=ROOT/'semantic_results';out.mkdir(exist_ok=True)
    name='sentence-transformers/all-MiniLM-L6-v2'
    offline=(ROOT/'hf_cache/hub/models--sentence-transformers--all-MiniLM-L6-v2').exists()
    tok=AutoTokenizer.from_pretrained(name,local_files_only=offline);model=AutoModel.from_pretrained(name,local_files_only=offline).eval()
    model=torch.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8)
    a=pd.read_csv(ROOT/'articles.csv',encoding='gb18030',dtype=str).fillna('')
    fields=['prod_name','product_type_name','product_group_name','colour_group_name','department_name','garment_group_name','detail_desc']
    texts=a[fields].apply(lambda row:'; '.join(v for v in row if v),axis=1).tolist()
    vectors=[]
    with torch.no_grad():
        for i in range(0,len(texts),128):
            inputs=tok(texts[i:i+128],padding=True,truncation=True,max_length=128,return_tensors='pt')
            h=model(**inputs).last_hidden_state;mask=inputs['attention_mask'][:,:,None]
            vec=(h*mask).sum(1)/mask.sum(1).clamp_min(1)
            vectors.append(torch.nn.functional.normalize(vec,dim=1).numpy())
            if i%1280==0:print('encoded',i,flush=True)
    np.save(out/'sbert.npy',np.concatenate(vectors))
    (out/'embedding_manifest.json').write_text(json.dumps(dict(model=name,revision=model.config._commit_hash,pooling='attention-mask mean + L2',quantization='dynamic int8 Linear',max_length=128,fields=fields,article_sha256=hashlib.sha256((ROOT/'articles.csv').read_bytes()).hexdigest(),item_ids=a.article_id.tolist())),encoding='utf-8')
    print('encoding complete',flush=True)
if __name__=='__main__':main()
