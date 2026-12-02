import json,hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from experiment import ROOT
OUT=ROOT/'priority_results'

def main():
    r=json.loads((OUT/'metrics.json').read_text());s=r['stages']
    from priority_experiments import ci
    scores=pd.read_csv(OUT/'development_map_values.csv');cohorts=pd.read_csv(ROOT/'full_results/development_test_users.csv')
    assert np.allclose(scores.baseline,cohorts.classifier_map12)
    gate=s['4_cohorts'];chosen=np.array([scores.loc[i,gate['gates'][c]] for i,c in enumerate(cohorts.cold)])
    gate['map_effect']=ci(chosen,scores[gate['global_selected']].to_numpy())
    for cohort in gate['cohort_results']:
        mask=cohorts.cold==cohort
        gate['cohort_results'][cohort]['global_map12']=float(scores.loc[mask,gate['global_selected']].mean())
    (OUT/'metrics.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
    lines=['# 六项优先级实验报告','',
    '六项为独立对照，不将增益相加。验证用于选择，最后一周已反复查看，为开发参考而非独立盲测。负结果完整保留。','']
    p=s['1_recall'];lines+=['## 1. 热门保底、近期复购与分人群召回','', '|预算|验证选择|开发Recall|旧融合Recall|热门Recall|','|---|---|---:|---:|---:|']
    for k,policy in p['selected_on_validation'].items():
        z=p['results']['development_test'];lines.append(f'|{k}|{policy}|{z[policy+"@"+k]["recall"]:.5f}|{z["old@"+k]["recall"]:.5f}|{z["popular@"+k]["recall"]:.5f}|')
    lines+=['','recent10/recent20保留90%/80%热门名额，其余为30天内复购；不足由热门补齐。segmented仅活跃用户用20%近期复购，其余使用热门。候选可以超出旧候选池，此项只衡量召回，没有直接接入后续固定池排序实验。','']
    for key,title in [('2_features','2. 长短期偏好、多窗口热度和召回证据'),('3_negatives','3. 混合困难负例')]:
        p=s[key];lines+=['## '+title,'','|方案|验证NDCG|验证MAP|开发NDCG|开发MAP|','|---|---:|---:|---:|---:|']
        for name,z in p['results']['development_test'].items():
            v=p['results']['validation'][name];lines.append(f'|{name}|{v["ndcg10"]:.5f}|{v["map12"]:.5f}|{z["ndcg10"]:.5f}|{z["map12"]:.5f}|')
        lines+=['',f'MAP配对增量：{p["map_effect"]}；训练：{p["training"]}。','']
    lines+=['第2项：25→46特征，增加7/30/90天品类、颜色、部门偏好及购买次数，近期价格中位数差，复购/热门/CF列表成员标记，多路成员数，以及3/14天热度与变化。成员标记不等于完整线上召回日志。','',
    '第3项：均匀100负例，对比50个高热门/CF分数困难负例+50个均匀负例；同正例、同候选、同训练预算，无模型分数挖掘和未来标签注入。','']
    p=s['4_cohorts'];lines+=['## 4. 冷用户与沉默用户分组策略','',f'验证选择的分组路由：{p["gates"]}；全局对照为{p["global_selected"]}。','', '|策略|验证MAP|开发MAP|开发NDCG|','|---|---:|---:|---:|']
    for name,z in p['results']['development_test'].items():lines.append(f'|{name}|{p["results"]["validation"][name]["map12"]:.5f}|{z["map12"]:.5f}|{z["ndcg10"]:.5f}|')
    lines+=['',str(p['cohort_results']),'',f'MAP增量及配对区间：{p["map_effect"]}。','', '分组路由只在baseline/rich/mixed/候选内热门排序间选择；并非新训练三个独立模型。冷用户验证样本少，可能过拟合。','',
    '## 5. 扩大样本与向前历史回测','', '|评估窗口|每训练周用户数|训练用户窗口|正例|MAP@12|NDCG@10|','|---|---:|---:|---:|---:|---:|']
    for fold,methods in s['5_temporal'].items():
        for size,z in methods.items():lines.append(f'|{fold}|{size}|{z["training"]["user_windows"]}|{z["training"]["positives"]}|{z["evaluation"]["map12"]:.5f}|{z["evaluation"]["ndcg10"]:.5f}|')
    lines+=['','train3为08-19标签周，只用08-05、08-12窗口训练；train4为08-26标签周，只用此前三个窗口。每周500对比2000用户；同特征/训练周/参数。为开发后设计的回溯验证，不是新的未查看数据。','',
    '## 6. 属性增强双塔与GRU用户塔','', '|模型|验证Recall@100|开发Recall@100|固定池验证MAP|固定池开发MAP|','|---|---:|---:|---:|---:|']
    for name,z in s['6_neural']['models'].items():
        v=z['results']['validation'];t=z['results']['development_test'];lines.append(f'|{name}|{v["retrieval100"]["recall"]:.5f}|{t["retrieval100"]["recall"]:.5f}|{v["fixed_pool_rescoring"]["map12"]:.5f}|{t["fixed_pool_rescoring"]["map12"]:.5f}|')
    lines+=['','属性增强为商品ID+商品类型embedding+冻结SBERT向量投影；时间衰减均值塔对比GRU用户塔。训练四轮，批内负样本屏蔽重复商品。GRU未实现额外目标注意力精排；这里测试序列用户塔的召回和内积重评分。零历史用户走热门兜底。模型权重保存时不重复存储冻结SBERT，加载需使用原语义缓存。','',
    '## 复现与限制','', '`python priority_experiments.py` → `python priority_report.py`。依赖此前full_results缓存、完整历史缓存与SBERT缓存。代码与聚合证据可公开，用户级结果和大缓存不上传。','',
    '所有树模型seed=42、180轮、深度6、学习率0.08；负例最多100。独立实验不等于完整串联后效果，需另做组合验证才能声称端到端提升。单种子、小人群、多组选择存在不确定性，不能把数值上涨等同于稳定显著收益。']
    (ROOT/'六项优先级实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    manifest={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['priority_experiments.py','priority_neural.py','priority_report.py']}
    (OUT/'source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print('six-stage report generated')
if __name__=='__main__':main()
