import json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'advanced_results'
r=json.loads((OUT/'metrics.json').read_text())
names=['fusion','two_tower','mind_variant','fusion_two_tower','fusion_mind_variant','catboost','target_attention','gru_attention','dpp_1','dpp_4']
lines=['# 改进版实验：贡献与实际效果','',f'验证集预选最终排序方案：**{r["selected_on_validation"]}**。训练与评估总耗时 {r["seconds"]:.1f} 秒。','',
'| 方法 | 验证 NDCG@10 | 测试 NDCG@10 | 测试 Recall@100 | 测试品类比例@10 |','|---|---:|---:|---:|---:|']
for name in names:
    v=r['validation'];t=r['test'];rec=t.get(name+'_recall100')
    lines.append(f'| {name} | {v[name+"_ndcg10"]:.5f} | {t[name+"_ndcg10"]:.5f} | {rec if rec is not None else "不适用，仅输出10"} | {t[name+"_category10"]:.4f} |')
lines+=['','## 增量贡献（测试，配对用户 bootstrap）','']
for name,e in r['effects'].items():lines.append(f'- {name}：NDCG 绝对差值 {e["delta_ndcg10"]:+.5f}；95% CI {e["ci95"]}。')
lines+=['','区间跨零时不能声称稳定显著提升；单周单随机种子结果不代表跨时间泛化。','',
'## 实现与实验边界','',
'- 双塔：行为均值用户塔、共享商品表示空间、批内负样本对比训练、重复商品负例屏蔽；没有复现原项目用户ID/年龄塔。',
'- MIND：4兴趣、3轮动态路由、最大兴趣得分的简化变体；非原论文 label-aware attention 完整复现。与双塔使用相同训练样本和总候选预算。',
f'- 召回训练仅使用09-02之前的 {r["retrieval_examples"]} 个用户样本，每用户取最后一天目标及此前严格早于该日的历史；按数据遍历前20000个合格用户截断，存在样本选择偏差。4轮训练，未做超参搜索。',
'- 排序：与旧 CatBoost 相同的600个训练用户、100候选和8个统计特征；目标注意力与GRU各训练6轮，ID embedding从头训练，未共享召回预训练参数。历史沿用基线的最近30个不同商品，重复行为被压缩、同日顺序没有真实时序保证。没有引入时间特征，因此不宣称完成时间增强DIEN。',
'- 神经排序输入特征仅用训练集均值方差归一化；空历史权重置零。PAD=0，所有真实商品索引加1。',
'- DPP：对CatBoost前30个候选，以TF-IDF Gram矩阵和相关性质量权重做贪心选10。核矩阵为半正定，含退化回退。',
'- 融合实验：基础融合与新神经召回按等权RRF再合并至100个候选；未训练新的联合排序模型，不把召回变动和排序变动混为一个增益。',
'- 零历史用户的神经召回回退到基础融合。静态全商品目录可用是假设，未评估真实上架时间。',
'- 神经模型未改善时仍保留为负结果，不据测试集重新选择模型。模型、归一化参数、逐用户指标已保存。','',
'## LLM 独立试验','']
p=OUT/'llm_metrics.json'
if p.exists():
    llm=json.loads(p.read_text());lines.append(f'模型：{llm["model"]}；逐商品Yes/No多token条件似然；每周前20位同序抽样用户，CatBoost Top10固定集合。')
    for split,rows in llm['results'].items():
        df=pd.DataFrame(rows);lines.append(f'- {split}：基线 NDCG={df.baseline_ndcg10.mean():.5f}，LLM NDCG={df.llm_ndcg10.mean():.5f}，平均耗时={df.seconds.mean():.2f}s/用户。')
    lines.append('这只是小模型小样本可行性测试，不能与600人主实验直接比较，也不能推断Qwen或其他大模型表现。')
else:lines.append('LLM评分代码已实现，尚无成功运行指标。查看llm.log确认具体阻塞；不报告或虚构LLM增益。')
lines+=['','## 简历中可以新增的贡献','',
'实现并训练行为双塔、多兴趣动态路由召回与GRU目标注意力排序，构建固定候选预算的模块消融实验；以逐用户配对bootstrap量化收益不确定性，并实现DPP多样性重排。最终保留模型与数值以本报告验证选型及测试结果为准。',
'不要将所有新增模块写成“均提升效果”；能解释复杂模型为何未胜出，也是实验与工程判断能力的证据。','',
'## 复现','',
'`python advanced_experiment.py`；`python -m unittest test_experiment.py test_neural.py`；可选 `python llm_experiment.py`；最后 `python advanced_report.py`。',
'数据变更后需清理advanced_results/dataset.pkl及旧近期缓存再运行。LLM依赖在llm_deps，模型缓存在hf_cache；不修改原始CSV。']
(ROOT/'改进版实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
print('report generated')
