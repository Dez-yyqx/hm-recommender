# 最新版本：完整历史与排序目标对照

验证选择 classifier，候选预算 1000。同批1000用户开发参考评估：NDCG@10=0.04371，MAP@12=0.02960，候选Recall=0.46248。预算与上版不同，不能把总体差异解释为相同成本收益。详见[完整报告](完整历史与排序实验报告.md)。

恢复完整历史后分层：{'recent_active': 768, 'recovered': 156, 'true_cold': 76}。训练正例 9489，样本 809489。以下保留前版实验结果以便追溯。

# H&M 行为与语义融合推荐实验

基于 H&M 交易数据的个人离线研究项目。参考原课程：https://github.com/decodingai-magazine/personalized-recommender-course 。本仓库为独立实验实现，不是原课程完整复现。

## 主要结果

验证集选择 semantic10__semantic_features；同一批1000名购买用户开发参考周：
- NDCG@10：0.02334 → 0.03871，相对变化 65.84%。
- Recall@100：0.08421 → 0.15055。
- NDCG绝对增量配对bootstrap 95% CI：[0.00857, 0.02235]。

重要限制：最终周此前已多次查看，属于开发参考，不能称为全新盲测或线上收益。不是相对原开源项目的严格复现提升。语义模块的独立增益不显著，不能把整体提升归因于SBERT。

## 系统与实验

近期热门 / 复购 / Item-CF / Sentence-BERT → 固定100候选配额融合 → CatBoost行为与语义特征排序。另含双塔、MIND变体、GRU、DPP、LLM负结果。

排序训练由单窗口600用户、141正例扩展为两个历史窗口6000用户窗口、1,050,442候选样本、2417正例。训练时间和候选构造也有变化，不能把该差异纯归因于规模。

主改进：明确复购路、近期热度、候选配额与日期特征。SBERT的价值由固定候选池特征消融和0/10/20候选配额对照单独评估。

## 数据与复现

自行通过合法渠道获取H&M数据，将 articles.csv、customers.csv、transactions_train.csv 放在项目根目录。本仓库不分发原始数据、用户ID、逐用户结果、模型权重或缓存。

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-semantic.txt
.venv/Scripts/python experiment.py
.venv/Scripts/python semantic_encode.py
.venv/Scripts/python semantic_experiment.py
.venv/Scripts/python ablation_experiment.py
.venv/Scripts/python semantic_report.py
.venv/Scripts/python semantic_demo.py
.venv/Scripts/python -m unittest test_experiment.py test_neural.py test_semantic.py
```

提供的数据中articles.csv为GB18030；若使用官方UTF-8版本，需修改读取编码。当前编码脚本支持本机缓存模式；首次下载需要联网。固定seed=42，CPU运行。换数据/参数后应清除相应实验缓存重新执行。每日交易不具有小时级时间精度。

## 指标账本

evidence/experiment_ledger.csv 按run_id、split、方法与指标保存全部阶段。每个run目录包含完整指标及置信区间，manifest包含内容SHA256。不同600/1000用户协议不能直接做逐行增益比较。source_manifest记录打包时源码版本，不声称能追溯早期每次执行的源码快照。

## 简历表述

构建H&M服装推荐离线实验系统，融合近期热门、复购、Item-CF及Sentence-BERT候选，固定100候选预算并引入日期与行为特征；扩展至6000用户窗口训练，在1000名购买用户开发参考评估中NDCG@10由0.02334提升至0.03871，完成召回配额、语义特征及逐组删除重训消融，使用配对bootstrap量化不确定性。

## GitHub 上传

此目录为上传白名单，不要把上级H&M目录整体上传。
```powershell
git init
git add .
git commit -m "Add reproducible H&M recommendation experiments"
git branch -M main
git remote add origin https://github.com/YOUR_ACCOUNT/hm-recommender.git
git push -u origin main
```
先在自己的GitHub账号创建空仓库，将示例地址替换为实际地址。发布前自行选择许可证；本打包不擅自为上游内容重新授权。

## 完整历史扩展

已新增完整历史恢复、冷用户诊断、100/300/500/1000候选曲线、MAP@12及分类/PairLogit对照。运行 `python full_history_experiment.py` 和 `python full_history_report.py`，结果见《完整历史与排序实验报告.md》。上方结果为V3历史基线，不代表最新版本必然更好。

## 六项独立实验

见[六项优先级实验报告](六项优先级实验报告.md)：召回策略、长短期特征、混合负采样、分人群路由、历史回测、属性增强神经召回。运行 `python priority_experiments.py` 和 `python priority_report.py`。各项独立比较，不能把增益相加。
