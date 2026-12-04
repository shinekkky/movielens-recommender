# User Behavior Recommendation System

基于 MovieLens 1M 用户行为数据的电影推荐系统。项目按批次实现数据处理、时间切分、多路召回、排序、重排、离线评估、用户分群/冷启动和 Streamlit 展示。

> 当前进度：**Batch 1 至 Batch 5 已完成**（数据清洗、用户内时间切分、
> 正反馈矩阵、泄漏检查、四路召回与融合、Validation 离线评测、
> 全局滚动时间窗口、特征工程、LR / LightGBM 排序与实验记录）。
> 重排、Test 最终评估和前端尚未实现，README 会随批次推进更新。

## 1. 当前成果

- 原始三表读取：`ratings.dat`（1,000,209 行）、`movies.dat`（3,883 行）、`users.dat`（6,040 行）。
- 逐行格式校验（`::` 分隔、latin-1 编码），防止 pandas 静默丢行/错列。
- 清洗：类型转换、时间戳解析、类型列表、上映年份、年龄/职业标签、ZIP5 派生。
- 18 项质量检查：15 pass、1 warn（81 个非 5 位 ZIP）、2 info（177 部无评分电影；正反馈规则）。
- 输出 Parquet 清洗表、10 张统计表、7 张统计图、JSON 元数据与 Markdown 报告。
- Batch 2：按用户内 `(timestamp, movie_id)` 稳定排序执行 80%/10%/10% 时间切分。
- Batch 2：Train 797,758 / Validation 99,692 / Test 102,759，合计 1,000,209。
- Batch 2：生成 Train 全交互矩阵与正反馈矩阵（rating >= 4），以及 Train-only 用户历史。
- Batch 2：12 项泄漏/一致性检查为 11 pass、1 warn、0 fail；同 timestamp 跨边界情况单列为告警事实。
- Batch 3：实现统一 `BaseRecommender` / `Recommendation` 接口与三类召回。
- Batch 3：Popular 使用 Train Positive 唯一用户数；ItemCF 使用稀疏 Cosine + Top-K 邻居；UserCF 使用按需稀疏用户相似度。
- Batch 4：`implicit` 库隐式反馈 ALS（Train Positive 置信矩阵，固定种子 + 单线程 BLAS 可复现）。
- Batch 4：Weighted Score Fusion（各路 min-max 归一化后加权）与 Reciprocal Rank Fusion。
- Batch 4：Validation Positive 离线评测体系（Recall / Precision / NDCG / HitRate / Coverage@K）。
- Batch 4：轻量实验管理（experiment_id、配置快照、阶段耗时、run.log、失败记录）。
- Batch 5：全局滚动时间窗口构造排序训练集，严格以 window.history 生成召回/特征、以 label_window 构造标签。
- Batch 5：34 个固定顺序特征（用户、物品、交互、四路召回与融合），候选内负采样。
- Batch 5：Logistic Regression 与 LightGBM 排序器，统一 `RankingService`，支持保存/加载。
- Batch 5：完整评估用户候选统计（5,789 用户、1,185,684 唯一候选）、候选池 Recall 与排序前后八算法对比。
- 370 个测试覆盖加载、清洗、切分、矩阵、泄漏检查、召回/融合、全局窗口、特征、排序器、服务与评估。

## 2. 目录结构

```
configs/                 # 配置文件（数据路径、切分比例、评估 K 值等）
configs/ranking.yaml     # Batch 5 全局窗口、特征、排序与实验参数
data/
  raw/ml-1m/             # 原始 MovieLens 1M（由下载脚本生成）
  processed/             # 清洗后 Parquet
  split/                 # Batch 2 切分、矩阵、ID 映射与元数据
  recommendations/       # Batch 3/4 召回结果、ALS 因子、相似度缓存与运行元数据
  features/              # 特征工程产物（后续批次）
src/
  data/                  # 加载、清洗、统计、绘图、切分、矩阵、泄漏检查、报告
  evaluation/            # Batch 4 指标、评测器、实验管理、报告
  features/              # 用户/电影/交互特征（后续）
  ranking/               # Batch 5 全局窗口、特征、候选、LR/LightGBM、排序服务、报告
  recall/                # 统一接口、Popular / ItemCF / UserCF / ALS、融合、稀疏相似度
  ranking/               # LR / LightGBM（后续）
  reranking/             # MMR、冷启动（后续）
  evaluation/            # 离线指标、Bootstrap、消融（后续）
  pipeline/              # 端到端流程（后续）
  utils/                 # 配置、日志、IO、环境信息
scripts/                 # 命令行入口
models/                  # 模型产物（后续）
notebooks/               # 探索性分析
reports/
  figures/               # Batch 1 统计图
  split_report.md        # Batch 2 切分与泄漏检查报告
  experiment_results/    # 指标 JSON/CSV 与 Batch 3 召回摘要
  experiments/batch4/    # Batch 4 实验记录（experiment.json、metrics.csv、run.log 等）
  experiments/batch5/    # Batch 5 排序实验记录
artifacts/ranking/       # Batch 5 特征、训练数据、验证候选与模型（已 gitignore）
docs/reports/            # Batch 3 / Batch 4 / Batch 5 验收报告
tests/                   # Pytest
app/pages/               # Streamlit（后续）
```

## 3. 环境

- Python 3.14.7（开发环境实测）
- 依赖固定版本见 `requirements.txt`（pandas 3.1、scikit-learn 1.9、implicit 0.7.3、LightGBM 4.7、Streamlit 1.67 等）

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`implicit` 的 ALS 训练建议设置单线程 BLAS，避免线程过度订阅：

```bash
export OPENBLAS_NUM_THREADS=1   # Windows CMD: set OPENBLAS_NUM_THREADS=1
```

## 4. 数据获取

```bash
python scripts/download_data.py
```

脚本会下载官方 `ml-1m.zip` 到 `data/raw/`，校验压缩包条目安全性与解压后文件大小。若本机 curl 访问 GroupLens 出现证书错误，本项目使用 `certifi` 的 CA 包完成下载。

## 5. 运行 Batch 1

```bash
python scripts/run_batch1_data.py
```

真实运行约 6 秒，输出：

- `data/processed/{ratings,movies,users}.parquet`
- `reports/data_quality_report.md`
- `reports/experiment_results/batch1_data_quality.json`
- `reports/experiment_results/batch1_*.csv`（10 张统计表）
- `reports/figures/fig01–fig07*.png`

## 6. 运行 Batch 2

```bash
python scripts/run_batch2_split.py
```

通常 5–17 秒（含独立泄漏校验；差异主要来自系统文件缓存），输出：

- `data/split/{train,validation,test}.parquet`
- `data/split/*_positive.parquet`
- `data/split/user_history.parquet`（仅 Train）
- `data/split/train_interaction_matrix.npz`
- `data/split/train_positive_matrix.npz`
- `data/split/{user_id,movie_id}_mapping.json`
- `data/split/split_metadata.json`
- `reports/split_report.md`
- `reports/experiment_results/batch2_split_summary.csv`
- `reports/experiment_results/batch2_user_split_stats.csv`
- `reports/experiment_results/batch2_item_coverage.csv`
- `reports/experiment_results/batch2_leakage_checks.json`

## 7. 运行 Batch 3

```bash
python scripts/run_batch3_recall.py
# 可选：指定用户 / Top-K / 用户数
python scripts/run_batch3_recall.py --user-id 1 --user-id 318 --top-k 10 --sample-users 20
```

真实运行约 1.7 秒，默认对 20 个确定性等间隔用户各生成 Top-10 召回：

| 算法 | 有结果用户 | 推荐数 | 平均候选数 | 平均邻居数 | 平均耗时 | P95 |
|---|---:|---:|---:|---:|---:|---:|
| Popular | 20/20 | 200 | 3350.1 | 0 | 1.32 ms | 1.53 ms |
| ItemCF | 20/20 | 200 | 555.6 | 3482.5 | 0.54 ms | 0.76 ms |
| UserCF | 20/20 | 200 | 903.3 | 50.0 | 16.83 ms | 18.08 ms |

输出：

- `data/recommendations/batch3/{popular,item_cf,user_cf}.parquet`
- `data/recommendations/batch3/item_similarity_topk.npz`
- `data/recommendations/batch3/batch3_request_stats.parquet`
- `data/recommendations/batch3/batch3_model_stats.json`
- `data/recommendations/batch3/batch3_run_metadata.json`
- `reports/experiment_results/batch3_recall_summary.csv`
- `reports/experiment_results/batch3_recall_samples.csv`
- `docs/reports/batch3.md`

运行边界：

- 只读取 `train_positive_matrix.npz` / `train_interaction_matrix.npz`。
- Validation/Test 不进入 Popular 统计、用户历史、ItemCF/UserCF 相似度或候选生成。
- ItemCF 完整相似度在 Top-K 截断前对称化；Top-K 邻居列表按物品方向保存。
- UserCF 不创建 dense User×User 矩阵，按请求用户计算稀疏相似度行并缓存邻居。
- 未知用户、空历史、无邻居、无候选等情况返回空结果和原因，不伪造推荐。

## 8. 运行 Batch 4

```bash
python scripts/run_batch4_als_fusion.py            # 完整实验（全部 5,789 名可评估用户）
python scripts/run_batch4_als_fusion.py --quick    # 快速抽样模式
python scripts/run_batch4_als_fusion.py --user-id 1 --user-id 2
```

流程：加载 Train-only 产物 → 训练 ALS（`implicit` CPU，固定种子 + 单线程 BLAS）→
四路召回各取 Top-100 候选（每用户每路只调用一次）→ 数组版 Weighted / RRF 融合 →
Validation Positive 离线评测六种算法 → 写实验记录与报告。

输出：

- `data/recommendations/batch4/als_factors.npz`、`als_metadata.json`
- `data/recommendations/batch4/batch4_run_metadata.json`
- `reports/experiments/batch4/experiment.json`（实验 ID、配置快照、阶段耗时、失败记录）
- `reports/experiments/batch4/metrics.csv`（六种算法 × K 的指标）
- `reports/experiments/batch4/user_segment_metrics.csv`（按 Train 正反馈历史长度分层）
- `reports/experiments/batch4/recall_samples.csv`（前 10 名评估用户 × 六算法 Top-K 样例）
- `reports/experiments/batch4/performance.json`、`run.log`
- `docs/reports/batch4.md`

评测口径：

- Relevant = 用户 Validation Positive（rating >= 4）中映射内的电影。
- 推荐历史与已看过滤只用 Train；Validation 仅作评估标签，Test 全程不加载。
- 指标：Recall@K、Precision@K（分母固定 K）、NDCG@K、HitRate@K、Coverage@K。
- Coverage 分母默认为 Train Positive 可支持电影（`coverage_universe: train_positive_items`）。
- 用户分层按 Train 正反馈历史长度（`segment_edges: [10, 50]`）划分，不使用 Validation/Test。
- 6,040 名 Validation 用户中 5,789 名有映射内正反馈可评估，251 名因无 Validation 正反馈被排除并记录。

## 9. 运行 Batch 5

```bash
python scripts/run_batch5_ranking.py
```

配置：[configs/ranking.yaml](configs/ranking.yaml)。核心边界：

- 只用 Batch 2 的 **Train**，在全局时间轴上构造 8 个滚动窗口；
  每个窗口 history 严格 `timestamp < cutoff`，标签只来自
  `[cutoff, cutoff+90d)` 且仍在 Train 内。
- 每个窗口使用自己的 history 快照训练四路召回、构造候选和特征；
  label_window 不进入特征或召回。Validation 只用于最终评估，Test 不加载。
- 候选只从四路召回结果产生；负样本只从候选中抽取，比例为 3:1。
- 34 个固定顺序特征，版本 `batch5-v1`；训练与推理共用 `FeatureContext` / `FeatureBuilder`。
- LR 与 LightGBM 使用固定随机种子、保存/加载一致；统一 `RankingService` 负责 Top-K、去重、已看过滤。

实际全量运行约 230 秒（含 8 个窗口的候选/特征构造与 1,185,684 个 Validation 候选的排序）。
Batch 5 实际结果（5,789 名可评估 Validation 用户）：

| 算法 | R@10 | R@20 | P@10 | NDCG@10 | HR@10 | C@10 |
|---|---:|---:|---:|---:|---:|---:|
| Popular | 0.0493 | 0.0942 | 0.0447 | 0.0585 | 0.2589 | 0.0358 |
| ItemCF | 0.0812 | 0.1345 | 0.0583 | 0.0832 | 0.3450 | 0.1316 |
| UserCF | 0.0937 | 0.1619 | 0.0620 | 0.0891 | 0.3688 | 0.2055 |
| ALS | 0.0472 | 0.0871 | 0.0210 | 0.0339 | 0.1828 | 0.6176 |
| Weighted Fusion | 0.0855 | 0.1388 | 0.0599 | 0.0871 | 0.3534 | 0.2964 |
| RRF Fusion | 0.0792 | 0.1295 | 0.0583 | 0.0816 | 0.3444 | 0.0926 |
| **LR Ranker** | **0.0870** | **0.1423** | **0.0611** | **0.0884** | 0.3576 | 0.1206 |
| LightGBM Ranker | 0.0838 | 0.1384 | 0.0602 | 0.0834 | **0.3619** | 0.1466 |

- 排序训练样本 40,567（正 10,813 / 负 29,754），来自全局窗口的重叠用户；539 个用户组。
- 候选统计：5,789 用户全部有候选，1,185,684 个唯一候选，平均 204.8 个/用户；
  候选池 Recall = 0.5768，是排序后指标的上界参考。
- LR 在 Recall/NDCG 上略优于加权融合；LightGBM 在当前参数下未超过 LR，结果如实保留。
- 输出：`artifacts/ranking/{models,datasets,features}/`、
  `reports/experiments/batch5/`、`docs/reports/batch5.md`。

## 10. 测试

```bash
python -m pytest -q
```

测试使用真实 MovieLens 数据与小型手工稀疏矩阵；校验行数、数据类型、ID 关联、评分范围、时间范围、标签映射、统计一致性、切分重构、矩阵内容、映射可逆性、泄漏检查、手算相似度、dense 参考对照、Top-K、缓存、冷启动、ALS 因子可复现性、融合去重与元数据、全局时间窗口、特征泄漏、LR/LightGBM、排序服务、指标与实验记录。当前结果：**370 passed**（Batch 5 新增 83 项）。

## 11. 关键设计规则

- **时间切分防泄漏**：按 `(user_id, timestamp, movie_id)` 使用 `mergesort` 排序后做 80%/10%/10% 切分；用户画像、物品统计和协同过滤矩阵只使用 Train。
- **召回防泄漏**：Popular 仅统计 Train Positive；ItemCF/UserCF 仅基于 Train Positive 计算相似度；ALS 仅以 Train Positive 置信矩阵训练；用户历史和已看过滤仅来自 Train 全交互；Validation 仅用于评估，Test 全程封存。
- **ALS 可复现**：固定 random_state 并用 `threadpool_limits(1)` 限制 BLAS 单线程，重复训练因子逐位一致。
- **融合稳定性**：Weighted 融合对各路分数按该路候选 min-max 归一化；RRF 常数 c=60；并列按 movie_id 升序；缺源只降级不报错。
- **全局时间窗口**：Batch 5 不用逐用户 80/20 训练排序器；用全局 cutoff 生成 history/label_window，避免跨用户未来穿透。
- **标签与特征隔离**：label_window 只用于标签；训练特征、物品统计、召回候选只从 window.history 计算。
- **候选内负采样**：负样本来自实际召回候选，负样本是未观测反馈而非明确负反馈。
- **排序边界**：Ranker 只在固定候选集合内重排，不扩大候选池；候选池 Recall 与 Top-K 指标分开报告。
- **ItemCF 稀疏策略**：物品共现与 Cosine 使用 SciPy 稀疏矩阵；Top-50 邻居落盘，完整相似度不长期保留，不转换为 dense。
- **UserCF 稀疏策略**：用户向量 L2 归一化后按需计算稀疏相似度行，不构建 6,040×6,040 dense 矩阵；Top-50 邻居按请求缓存。
- **稳定排序**：所有召回按分数降序、原始 `movie_id` 升序；Popular 并列可复现。
- **冷启动**：Train 无正反馈电影不产生 Popular 热度或 CF 相似度；本阶段不实现复杂冷启动策略。
- **未实现范围**：无 MMR、复杂冷启动、Test 最终评估、LLM/Agent/Function Calling、多 Agent、前端或分布式训练。
- **正反馈定义**：评分 `>= 4` 为正反馈；全交互矩阵与二值正反馈矩阵分开保存，实验报告必须注明使用哪一种。
- **短序列策略**：Batch 2 要求每个用户至少 20 条交互；本数据集全部满足，未过滤任何用户或评分。未来不足阈值会明确报错，不静默丢弃。
- **用户历史**：`user_history.parquet` 只包含 Train；Validation/Test 只作为评估标签，不允许进入召回历史过滤列表。
- **未观察交互 ≠ 负反馈**：未评分或未出现电影不定义为负反馈；负采样策略必须由后续训练阶段明确实现并记录。
- **无评分电影**：177 部目录电影不进入协同过滤矩阵；另有 16/27 部 Validation/Test 电影未在 Train 出现，保留在数据、映射和覆盖率报告中作为冷启动事实。
- **冷启动正反馈**：Validation 中 5 条（占其正反馈 0.0094%），Test 中 13 条（0.0245%）；协同过滤召回无法学习这些电影，Batch 6 需用类型元数据补充。
- **长尾**：Train 中 542 部电影交互数 ≤10，仅贡献 2,241 条交互（0.281%）；Popular 召回会天然偏向头部。
- **相同 timestamp**：使用 `movie_id` 作为确定性二级排序键；跨边界 tie 被记录，不解释为严格时间先后。
- **指标诚信**：所有指标由真实预测计算；离线指标提升不代表线上收益。

## 12. 后续批次

| 批次 | 内容 |
|---|---|
| Batch 2 | 用户时间切分、历史/正反馈矩阵、泄漏检查 — **已完成** |
| Batch 3 | Popular / ItemCF（余弦、IUF）/ UserCF — **已完成** |
| Batch 4 | implicit ALS、Weighted/RRF 融合、Validation 离线评测、实验记录 — **已完成** |
| Batch 5 | 全局滚动窗口特征工程、LR/LightGBM 排序、排序服务与对比 — **已完成** |
| Batch 6 | 已看过滤、MMR、冷启动、用户/电影分群 |
| Batch 7 | Precision/Recall/NDCG/MAP/HitRate/Coverage/Diversity、Bootstrap、消融 |
| Batch 8 | Streamlit、完整 README、实验报告、演示 |
