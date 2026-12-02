from pathlib import Path
import json
import pandas as pd
import importlib.metadata as metadata

root=Path(__file__).resolve().parent
out=root/'results'
r=json.loads((out/'metrics.json').read_text(encoding='utf-8'))
chosen=r['selected_on_validation']
lines=['# 实验报告与面试材料','',f'验证集选择：{chosen}。每周评估用户 {r["users_per_split"]}，候选预算 {r["candidate_k"]}。','',
'## 测试集结果','', '| 方法 | Recall（普通100/MMR10） | NDCG@10 | 品类比例@10 |','|---|---:|---:|---:|']
for name,v in r['test'].items():
    lines.append(f'| {name} | {v["recall_at_output_k"]:.5f} | {v["ndcg10"]:.5f} | {v["category_ratio10"]:.5f} |')
lines+=['','Recall 列含不同 K，不能直接比较普通方法与 MMR。所有 NDCG 都是在实际召回结果上计算的端到端指标。', '',
f'最终方案相对融合排序的 NDCG@10 差值配对 bootstrap 95% 区间：{r["test_ndcg_gain_vs_fusion_ci95"]}。跨零时不宣称显著提升。该区间仅描述抽样用户不确定性，不代表跨时间稳定性。','', '## 分人群诊断','']
df=pd.read_csv(out/'test_users.csv')
df['group']=pd.cut(df.history_length,[-1,0,5,15,1000],labels=['零历史','1-5','6-15','16+'])
for group,rows in df.groupby('group',observed=True):
    lines.append(f'- {group}：{len(rows)} 人，最终 NDCG@10={rows[chosen+"_ndcg10"].mean():.5f}，融合基线={rows.fusion_ndcg10.mean():.5f}。')
lines+=['','## 可使用的简历表述','',
'**H&M 服装推荐离线实验系统（个人项目）**','',
'- 使用分块读取处理约 3.49 GB 交易文件，按预测日重建用户历史和共现统计，建立训练、验证、测试三个不交叉标签周。',
'- 实现 Item-CF、TF-IDF 商品内容及热门多路召回，通过 RRF 合并固定 100 个候选，训练 CatBoost 对候选购买偏好排序。',
f'- 对每周 600 个确定性抽样购买用户评估，在验证集选择最终方案；测试 NDCG@10={r["test"][chosen]["ndcg10"]:.5f}，保存逐用户指标并进行配对 bootstrap 分析。',
'- 比较 MMR 对相关性与品类多样性的影响，补齐候选边界、时间约束和指标检查，提供可复现实验脚本。','',
'不要将数据总规模写成全量用户评估规模；不要写线上 CTR 提升、工业级 QPS、未训练的神经模型或未经验证的泛化收益。','',
'## 面试回答要点','',
'1. 为什么时间切分？预测未来购买只能使用预测日前可得信息；三个截止日分别重建 CF，防止未来共现泄漏。',
'2. 为什么不用未购买等于不喜欢？这里是隐式反馈，候选中的未观测交互只是采样负例，概率不应解释为真实 CTR。',
'3. 为什么候选固定100？隔离召回数量增长与策略提升；所有标签都保留在评估分母中。',
'4. 为什么 TF-IDF？它提供无需下载模型的可解释 CPU 内容基线，不能冒称语义大模型。',
'5. 为什么可能融合不如单路？固定预算下弱路会挤占强路候选；权重、季节变化与长尾噪声都需要逐项消融。',
'6. 为什么复杂重排未必更好？品类比例提高可能牺牲相关性，选择依据需预先定义，不能看测试集改参数。',
'7. 还缺什么？更多时间窗口、更多用户及随机种子、真正线上日志与负反馈、神经模型消融、模型索引联合发布与在线压测。','',
'## 运行信息','',f'总耗时 {r["seconds"]:.1f} 秒。串行对照诊断 P50/P95={r["latency_ms_p50_p95"]} ms，包含多种方法计算，不是在线服务性能。']
(root/'实验报告与简历.md').write_text('\n'.join(lines),encoding='utf-8')
(root/'requirements-lock.txt').write_text('\n'.join(f'{name}=={metadata.version(name)}' for name in ['numpy','pandas','scipy','scikit-learn','catboost']),encoding='utf-8')
print('\n'.join(lines[:22]))
