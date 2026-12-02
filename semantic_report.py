import json
from pathlib import Path
import pandas as pd
from catboost import CatBoostClassifier
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'semantic_results'
r=json.loads((OUT/'metrics.json').read_text());v=r['results']['validation'];t=r['results']['development_test'];selected=r['selected_on_validation']
lines=['# 语义召回与训练数据扩充实验','',f'验证集选中：**{selected}**。最后一周已在此前实验中查看，以下称开发参考周，不能作为全新盲测结果。','',
'## 实验结果','', '| 候选策略 / 排序模型 | 验证 NDCG@10 | 开发参考 NDCG@10 |','|---|---:|---:|']
for key in v:
    if '__' in key:lines.append(f'| {key} | {v[key]:.5f} | {t[key]:.5f} |')
lines+=['','| 候选策略 | 验证 Recall@100 | 开发参考 Recall@100 |','|---|---:|---:|']
for key in v:
    if key.endswith('_recall100'):lines.append(f'| {key} | {v[key]:.5f} | {t[key]:.5f} |')
lines+=['','语义配额相对纯行为配额的平均每用户增减命中：','']
for route in ['semantic10','semantic20']:
    lines.append(f'- {route}：新增{t[route+"_added_hits"]:.5f}，丢失{t[route+"_lost_hits"]:.5f}。')
lines+=['','## 贡献分解与不确定性','']
for name,e in r['effects'].items():lines.append(f'- {name}：开发参考周 NDCG 绝对差 {e["delta"]:+.5f}；用户配对 bootstrap 95% CI {e["ci95"]}。')
lines+=['','置信区间仅反映该用户样本上的不确定性，不能抵消反复查看测试周或多组比较带来的选择偏差。','',
'## 实现','',
'- 商品语义：sentence-transformers/all-MiniLM-L6-v2，通过Transformers加载，attention mask mean pooling与L2归一化，最大长度128，Linear层采用CPU动态INT8量化。模型commit与商品ID顺序保存在embedding_manifest.json。',
'- 7个商品文本字段编码；用户语义向量按购买距预测日的天数作14天尺度的指数加权。精确批量内积检索，不宣称使用ANN或Faiss。',
'- 行为召回：近7天热门、复购、Item-CF；复购按log(1+次数)乘日期衰减排序。',
'- behavior配额：热门60/复购20/CF20；semantic10：50/20/20/10；semantic20：40/20/20/20；去重后不足配额由热门补齐，总候选100。',
'- 语义排序特征：候选与用户衰减向量相似度、与最近5个不同商品最大相似度、与最后商品相似度。固定候选池比较behavior_features与semantic_features以隔离特征贡献。',
'- 增加近3/7天热度、用户商品购买次数、距上次购买天数、近期热度比例。所有统计仅使用截止日前交易。',
'- CatBoost三组模型使用相同训练候选并集和标签；8/13/16维特征分别对应基础/行为/语义版本，不注入漏召回正例。','',
'## 数据协议与限制','',
f'- 新训练：08-19、08-26两个截止日，每周最多3000名确定性抽样购买用户，共{r["training"]["users_windows"]}用户窗口、{r["training"]["rows"]}候选样本、{r["training"]["positives"]}正例。两个窗口可包含同一用户。',
'- 验证：09-09之后7天，1000名购买用户。开发参考：09-16之后7天，1000名购买用户。历史从06-01起；不是全体注册用户评估。',
'- 原模型训练于09-02窗口且只用600名用户；因此expanded_base对原模型的差异同时包含数据规模、时间窗口和训练候选变化，不能全部归因于样本量。',
'- 静态全商品目录假定预测时已知。未模拟上架时间，不能声称严格新品冷启动收益。',
'- 本轮没有扩展MIND、GRU训练；优先完成语义与行为特征的可审计贡献。未增加价格特征。',
'- 零历史用户不生成语义/CF/复购候选，通过热门回填。没有根据未来标签筛用户或强制补入正例。','',
'## 简历使用建议','']
baseline=t['original__original_model'];score=t[selected]
lines+=[f'可以报告：实现Sentence-BERT商品表示、日期衰减用户画像与固定预算多路候选融合；将排序训练扩充至{r["training"]["users_windows"]}个用户窗口，完成行为及语义特征消融。验证集选择的方案在1000名购买用户开发参考评估中NDCG@10为{score:.5f}，同批用户原模型为{baseline:.5f}。',
'只有指标与置信区间支持时才写“提升”；所有最终表述必须标注离线评估，不写线上CTR或全量用户收益。建议冻结配置后，获取新数据或建立未参与调参的时间窗口再做最终确认。','',
'## 复现','',
'`python semantic_encode.py` → `python semantic_experiment.py` → `python semantic_report.py`。编码依赖复用llm_deps，模型缓存复用hf_cache。',
'`python -m unittest test_experiment.py test_neural.py test_semantic.py`。',
'改变数据、模型、字段或候选配置后，应重新生成对应缓存；不得沿用旧samples.pkl与商品向量。']
mname=selected.split('__')[1]
model=CatBoostClassifier();model.load_model(str(ROOT/'results/ranker.cbm' if mname=='original_model' else OUT/(mname+'.cbm')))
raw_importance=model.feature_importances_
importance=sorted(zip(r['training']['features'],raw_importance),key=lambda x:-x[1]) if getattr(raw_importance,'ndim',0)==1 else []
lines+=['','## 所选模型的特征重要性','', '以下为模型内部重要性，不是特征的因果贡献；因果式归因仍需消融对照。','']
lines.extend(f'- {name}: {value:.3f}' for name,value in importance[:10])
(ROOT/'语义改进实验报告.md').write_text('\n'.join(lines),encoding='utf-8');print('selected',selected,'baseline',baseline,'result',score)
