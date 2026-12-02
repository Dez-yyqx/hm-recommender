import json,pickle
import hashlib,platform
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from experiment import ROOT,top
from full_history_experiment import evaluate
OUT=ROOT/'full_results'

def main():
    r=json.loads((OUT/'metrics.json').read_text());df=pd.read_csv(OUT/'development_test_users.csv');selected=r['selected_model']
    old=pickle.loads((ROOT/'semantic_results/samples.pkl').read_bytes())['development_test']
    m=CatBoostClassifier();m.load_model(str(ROOT/'semantic_results/semantic_features.cbm'))
    oldvalues=[]
    for row in old:
        ids=row['candidates']['semantic10'];ix=np.searchsorted(row['ids'],ids);scores=m.predict_proba(row['features'][ix])[:,1]
        z=evaluate(ids[top(scores,100)],row['truth']);oldvalues.append(dict(user=row['user'],**z))
    previous=pd.DataFrame(oldvalues);joined=df.merge(previous,on='user',validate='one_to_one');assert len(joined)==len(df)
    rng=np.random.default_rng(42);effects={}
    for metric in ['ndcg10','map12']:
        delta=(joined[selected+'_'+metric]-joined[metric]).to_numpy()
        effects[metric]=dict(previous=float(joined[metric].mean()),current=float(joined[selected+'_'+metric].mean()),delta=float(delta.mean()),ci95=np.percentile([rng.choice(delta,len(delta),replace=True).mean() for _ in range(2000)],[2.5,97.5]).tolist())
    r['comparison_previous']=effects
    r['ranking_objective_effects']={}
    for metric in ['ndcg10','map12']:
        delta=(df['classifier_'+metric]-df['pairwise_ranker_'+metric]).to_numpy()
        r['ranking_objective_effects'][metric]={'classifier_minus_pairwise':float(delta.mean()),'ci95':np.percentile([rng.choice(delta,len(delta),replace=True).mean() for _ in range(2000)],[2.5,97.5]).tolist()}
    r['cohort_scores']=df.groupby('cold')[[selected+'_ndcg10',selected+'_map12']].mean().to_dict('index')
    samples=pickle.loads((OUT/'samples.pkl').read_bytes())
    r['catalog_missing_count']=len(json.loads((OUT/'catalog_missing.json').read_text()))
    r['reproducibility']={'seed':42,'iterations':180,'depth':6,'learning_rate':.08,'thread_count':4,'python':platform.python_version(),'source_sha256':hashlib.sha256((ROOT/'full_history_experiment.py').read_bytes()).hexdigest(),'inputs':{name:{'bytes':(ROOT/name).stat().st_size,'mtime':(ROOT/name).stat().st_mtime} for name in ['articles.csv','customers.csv','transactions_train.csv']}}
    r['oracle_ndcg10']={};r['cohort_recall']={}
    for split in ['validation','development_test']:
        r['oracle_ndcg10'][split]={}
        for k in [100,300,500,1000]:
            vals=[]
            for row in samples[split]:
                hits=len(set(row['ids'][:k]) & row['truth'])
                vals.append(sum(1/np.log2(i+2) for i in range(min(hits,10)))/sum(1/np.log2(i+2) for i in range(min(len(row['truth']),10))))
            r['oracle_ndcg10'][split][str(k)]=float(np.mean(vals))
        r['cohort_recall'][split]={}
        for cohort in ['true_cold','recovered','recent_active']:
            subset=[row for row in samples[split] if row['cold']==cohort]
            if subset:r['cohort_recall'][split][cohort]={'users':len(subset),'recall100':float(np.mean([evaluate(row['ids'][:100],row['truth'])['recall'] for row in subset])),'recall1000':float(np.mean([evaluate(row['ids'],row['truth'])['recall'] for row in subset]))}
    (OUT/'metrics.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
    lines=['# 完整历史、召回预算与排序目标实验','',f'验证集预选候选预算：{r["selected_budget"]}；根据验证MAP@12选模型：{selected}。最后一周为已查看过的开发参考，非独立盲测。','',
    '## 冷用户诊断','',str(r['cold_diagnosis']),'','true_cold：所提供全历史中无此前交易；recovered：此前有交易但06-01以来无交易；recent_active：近期窗口有历史。','',
    '## 召回曲线','', '|策略/预算|验证Recall|开发Recall|开发命中用户比例|','|---|---:|---:|---:|']
    for key,v in r['curves']['development_test'].items():lines.append(f'|{key}|{r["curves"]["validation"][key]["recall"]:.5f}|{v["recall"]:.5f}|{v["hit_rate"]:.5f}|')
    lines+=['','理论NDCG@10上界（使用真实标签，只用于瓶颈诊断，不是可部署模型效果）：',json.dumps(r['oracle_ndcg10'],indent=2),'','分人群召回：',json.dumps(r['cohort_recall'],indent=2),'',
    'ids为完整策略；truncated仅缩短复购路历史，其他路仍使用完整偏好，所以是复购历史消融，不是所有特征完整历史消融。popular为近7天全局热门。较大K的收益属于预算扩大，不能称相同预算算法提升。','',
    '## 排序目标对照','', '|分组|Recall|NDCG@10|MAP@12|','|---|---:|---:|---:|']
    for key,z in r['ranking'].items():lines.append(f'|{key}|{z["recall"]:.5f}|{z["ndcg10"]:.5f}|{z["map12"]:.5f}|')
    lines+=['','分类减PairLogit的配对区间：',json.dumps(r['ranking_objective_effects'],indent=2),'','## 与上版同用户对照','',json.dumps(effects,ensure_ascii=False,indent=2),'','总体差异包含历史、候选预算、训练数据、特征和目标变化，不可全部归因于单个模块。',
    '本轮相对上版NDCG和MAP区间均跨零，尚不能声称稳定显著提升。同为100候选，新策略未胜过上版；1000候选也未胜过同预算热门召回。全历史复购路的消融未显示收益，说明恢复历史信息不等于应该增加陈旧复购曝光。','',
    '## 特征与训练','',str(r['training']),'',
    f'- 商品表缺少{r["catalog_missing_count"]}个历史商品ID；追加未知属性记录及零语义向量，保留其交易，不把缺失静默当作无历史。',
    '- 全量交易扫描恢复选定用户从数据起始时间的所有购买记录；各截止日商品均价与首次交易距今天数使用所有用户历史统计，不依赖评估用户子集。',
    '- CF仍用06-01以来的近期全体用户统计，用户种子与长期偏好恢复完整历史；不是把全部年份直接并入CF。',
    '- 新增年龄、购买渠道、价格偏好与差值、类型/颜色/部门/款式偏好、商品历史价格与首次观测年龄。customers年龄是静态快照，缺少历史版本，不声称严格时间一致的人口特征。',
    '- 候选：热门、复购、CF、偏好品类、同款式、语义；每100配额45/20/15/10/5/5，不足由热门补齐；各K取同一1000列表前缀。',
    '- 验证选择最小预算，使Recall至少达到验证Recall@1000的95%；排序使用验证MAP@12选模型。',
    '- 四个训练周每周2000用户窗口。两种目标使用同一数据：保留全部已召回正例，每用户窗口最多抽取100个负例。没有将漏召回正例强塞入候选。',
    '- PairLogit按用户窗口构造group_id；评估完整候选，不采样负例。全负组不提供成对监督，这是与分类目标的机制差异。',
    '- MAP@12分母min(真实不同商品数,12)，NDCG@10理想分母基于完整标签。重复推荐报错。',
    '- 现有多个时间窗口用于训练，不等于多个独立测试窗口；跨时间泛化仍待新数据验证。','',
    '## 复现','', '`python full_history_experiment.py` → `python full_history_report.py`；`python -m unittest test_full_history.py`。缓存变更需清理full_results内相应pickle重建。']
    (ROOT/'完整历史与排序实验报告.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(effects,indent=2))
if __name__=='__main__':main()
