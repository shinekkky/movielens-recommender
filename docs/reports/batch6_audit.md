# Batch 6.0 代码审计报告

- **审计日期**：2026-12-04
- **项目目录**：`算法/suanfa`
- **审计性质**：只读审计；除本报告外未修改业务代码、配置、数据、测试或实验产物
- **当前测试基线**：`370 tests collected`，`370 passed in 33.47s`
- **审计范围**：`src/recall/`、`src/ranking/`、`src/evaluation/`、`configs/`、`scripts/`、`tests/`、`artifacts/`、`reports/`、`docs/reports/`

> 本报告只陈述已存在的代码与产物。Batch 6 的策略层、用户状态路由、冷启动兜底和 MMR 尚未实现。

## 1. 当前项目结构与可复用资产

### 1.1 已有源码

```text
src/
├── data/             # Batch 1/2 加载、清洗、切分、矩阵、索引校验
├── recall/           # Batch 3/4 召回、ALS、融合、相似度、召回服务
├── ranking/          # Batch 5 全局窗口、特征、候选、LR/LightGBM、排序服务
├── evaluation/       # Batch 4/5 指标、评测器、实验记录、报告
├── features/         # 预留
├── pipeline/         # 预留
├── reranking/        # 预留（目前仅 __init__.py）
└── utils/            # 配置、日志、IO、环境
```

### 1.2 配置与入口

```text
configs/config.yaml       # 数据、切分、召回、ALS、融合、评估基础配置
configs/ranking.yaml      # Batch 5 全局窗口、特征、LR/LightGBM、路径
scripts/run_batch1_data.py
scripts/run_batch2_split.py
scripts/run_batch3_recall.py
scripts/run_batch4_als_fusion.py
scripts/run_batch5_ranking.py
```

### 1.3 已验证产物

Batch 5 实际产物存在且非空：

```text
artifacts/ranking/models/lr/model.bin
artifacts/ranking/models/lightgbm/model.bin
artifacts/ranking/datasets/training_dataset.parquet
artifacts/ranking/datasets/validation_candidates.parquet
artifacts/ranking/features/{training,validation}_feature_stats.json
reports/experiments/batch5/experiment.json
reports/experiments/batch5/metrics.csv
reports/experiments/batch5/user_segment_metrics.csv
reports/experiments/batch5/candidate_statistics.json
reports/experiments/batch5/performance.json
reports/experiments/batch5/run.log
docs/reports/batch5.md
```

Batch 5 全量实验实际结果：

- 8 个全局滚动窗口；
- 40,567 个训练样本（正 10,813 / 负 29,754）；
- 5,789 个可评估 Validation 用户；
- 1,185,684 个唯一候选，候选池 Recall = 0.576777；
- LR Ranker：Recall@10=0.0870、NDCG@10=0.0884、Coverage@10=0.1206；
- Weighted Fusion：Recall@10=0.0855、NDCG@10=0.0871、Coverage@10=0.2964；
- UserCF：Recall@10=0.0937、Recall@20=0.1619；
- ALS：Coverage@10=0.6176。

## 2. 当前从召回到排序的实际调用关系

### 2.1 Batch 3 召回链路

```text
scripts/run_batch3_recall.py
  -> RecallDataset.load(config)                         [src/recall/data.py]
  -> Popular / ItemCF / UserCF / ALS predictors         [src/recall/*.py]
  -> BaseRecommender.recommend_with_details             [src/recall/base.py:102]
  -> Recommendation / RecommendationOutcome             [src/recall/base.py:18,40]
  -> RecallEvaluator (只用于实验评估)
```

`RecallService` 只包含 `popular`、`item_cf`、`user_cf` 三种算法：

```text
src/recall/service.py:20  class RecallService
src/recall/service.py    ALGORITHMS = ("popular", "item_cf", "user_cf")
```

ALS 在 Batch 4 入口中被单独构建：

```text
scripts/run_batch4_als_fusion.py
  -> build four sources manually
  -> WeightedFusionRecommender / RRFFusionRecommender
  -> RecallEvaluator
```

因此当前**没有**一个统一的服务同时注册四路召回；`RecallService` 和新 ALS 的组合逻辑分散在脚本中。

### 2.2 Batch 5 离线排序链路

```text
scripts/run_batch5_ranking.py
  -> RecallDataset.load
  -> build_global_windows(window_quantiles, label_window_days)
  -> build_window_training_data
       -> build_source_recommenders
       -> build_candidates
       -> sample_training_candidates
       -> FeatureContext.from_history
       -> FeatureBuilder.build
  -> combine_window_training_data
  -> LRRanker / LightGBMRanker.fit
  -> build_validation_data (full Train)
  -> FeatureContext(full Train) + FeatureBuilder
  -> ranker_lists / lists_from_rank / lists_from_score
  -> RecallEvaluator.evaluate
  -> ExperimentTracker
```

关键文件：

```text
src/ranking/dataset.py:41       build_global_windows
src/ranking/train_data.py:56    build_window_training_data
src/ranking/train_data.py:143   build_validation_data
src/ranking/candidates.py:113   build_candidates
src/ranking/features.py:20      FeatureContext
src/ranking/feature_builder.py:18  FeatureBuilder
src/ranking/service.py:14       RankingService
src/ranking/evaluation.py:117   evaluate_lists
scripts/run_batch5_ranking.py
```

### 2.3 重要结论

当前存在完整可运行的**离线实验脚本链路**，但不存在一个面向单个用户的、可追踪的统一推荐工作流服务。Batch 5 脚本直接编排候选、特征、排序和评估；它不经过 `RankingService` 的最终结果封装，也不存在策略路由。

## 3. 十个审计问题的回答

### Q1：当前推荐链路从召回到排序的实际调用关系是什么？

已确认：

- 召回模型：`PopularRecommender`、`ItemCFRecommender`、`UserCFRecommender`、`ALSRecommender`。
- 召回接口：`BaseRecommender.recommend()` / `recommend_with_details()`。
- 融合：`WeightedFusionRecommender`、`RRFFusionRecommender`，以及 Batch 5 的数组融合函数。
- 特征：`FeatureContext` + `FeatureBuilder`。
- 排序：`LRRanker`、`LightGBMRanker`，共同实现 `BaseRanker`。
- 最终排序服务：`RankingService.rank()`，但 Batch 5 脚本实验使用了 `ranker_lists()`，没有经过它。
- 评估：`RecallEvaluator` 复用 Batch 4 的 Recall/Precision/NDCG/HitRate/Coverage。

不存在统一策略层或单用户端到端 `recommend(user_id)` 服务。

### Q2：Popular、ItemCF、UserCF、ALS、Weighted Fusion、RRF Fusion 的接口是否统一？

**部分统一。**

- 四种召回器都实现 `BaseRecommender` 的统一 `recommend()` / `recommend_with_details()`。
- Weighted/RRF Fusion 也实现 `BaseRecommender`。
- 都使用统一的 `Recommendation` / `RecommendationOutcome`。
- `RecallService` 仅注册前三路，ALS 在脚本中单独构建；融合可接受四路，但没有统一服务工厂。
- 因此数据结构统一，注册/编排入口不完全统一。

### Q3：LR Ranker 和 LightGBM 是否具有统一推理接口？

**是。**

```text
src/ranking/base.py:21  class BaseRanker
src/ranking/lr_ranker.py:21
src/ranking/lightgbm_ranker.py:27
```

两者统一提供：

- `fit(features, labels)`
- `predict_score(features)`
- `save(directory)` / `load(directory)`
- `feature_importance()`
- `metadata()`（包含模型版本、特征版本、超参数、训练样本统计）
- 固定随机种子；特征版本均为 `batch5-v1`。

LightGBM 使用的是二分类 `LGBMClassifier`，不是 LambdaMART / LGBMRanker / Group-wise LTR；现有报告和实现均未把它描述为 group-wise 模型。

### Q4：目前推荐服务是否能够根据用户状态切换策略？

**否。**

- `RecallService.get_recommender()` 只能在 Popular/ItemCF/UserCF 三个算法之间切换。
- `RankingService.set_ranker()` 只能在已训练的排序模型之间切换。
- 没有 `UserState`、`StrategyRouter`、`BaseRecommendationStrategy`。
- 没有冷启动/低活跃/正常活跃策略选择逻辑。
- 没有兜底策略链。

### Q5：是否已有用户历史长度、用户活跃度、物品热度等特征？

**是，Batch 5 已实现固定特征 schema，共 34 个特征**（`src/ranking/feature_schema.py`）：

用户特征：

- `user_history_count`
- `user_positive_count`
- `user_positive_ratio`
- `user_avg_rating`
- `user_history_recency_days`
- `user_activity_level`

物品特征：

- `item_history_count`
- `item_positive_count`
- `item_positive_ratio`（平滑）
- `item_avg_rating`
- `item_popularity_rank`
- `item_recent_popularity`
- `item_in_history`

用户—物品特征：

- `user_item_history_count`
- `user_item_last_interaction_gap_days`
- `user_item_mean_rating`
- `user_item_seen_flag`

召回/融合特征：

- `recall_source_count`
- 四路 rank / score / present 指示位
- `weighted_fusion_score/rank`
- `rrf_fusion_score/rank`

注意：`user_activity_level` 是 LR/LightGBM 的特征列，不是策略路由状态；其阈值当前来自
`configs/ranking.yaml` 的 `features.user_activity_edges: [10, 50]`。

### Q6：是否能够识别用户无历史、低活跃、正常活跃等状态？

**当前没有策略级状态识别。**

已有局部信号：

- `BaseRecommender.recommend_with_details()` 对未知用户返回 `unknown_user`。
- 对无 Train 交互用户返回 `no_train_history`（`src/recall/base.py:124-128`）。
- `FeatureContext` 能计算历史数量和活跃度特征。
- `RecallEvaluator` 能按 Train 正反馈历史长度做评估分层。

缺失：

- 显式的 `cold_start` / `low_activity` / `normal_activity` 状态枚举；
- 状态阈值配置；
- 状态识别服务；
- 状态与策略路由的连接；
- 用户状态判断不读取 Validation/Test 的独立测试。

### Q7：是否存在重复的过滤、去重、排序逻辑？

**存在，需在 Batch 6 统一，但不能直接粗暴重写。**

现有位置：

```text
src/recall/candidate.py:14      rank_candidates：过滤、稳定排序、截断
src/recall/fusion.py            各路去重、融合、稳定排序
src/ranking/candidates.py       union 去重、候选来源/融合列
src/ranking/service.py:14       RankingService.rank：再次去重、已看过滤、Top-K
src/ranking/evaluation.py       按 source rank / score / ranker 生成列表
src/recall/base.py              BaseRecommender 内的无历史/未知用户短路
```

Batch 6 应提取共享的候选过滤/去重/Top-K 逻辑，避免策略层再复制一套；但应保持现有测试和
Batch 5 行为不变。

### Q8：当前推荐结果是否保留候选来源、召回分数、排序分数和模型版本？

**大部分已保留，但没有统一的最终结果对象。**

- `Recommendation.metadata` 在召回/融合/服务层保存来源、排名/分数、模型版本。
- Batch 5 候选 DataFrame 保存：
  - `recall_sources`
  - 四路 rank/score
  - Weighted/RRF score/rank
  - `candidate_generation_version`
- `RankingService.rank()` 会把这些来源信息写入最终 `Recommendation.metadata`。
- Batch 5 验证候选 Parquet 保存了候选和特征；实验记录保存模型版本和指标。
- **缺少**统一的 `RecommendationResult`：没有 `fallback_used`、`fallback_reason`、
  `filtering_statistics`、`execution_trace`、`reranking_score` 等字段。
- **缺少**每阶段执行轨迹和策略选择轨迹。

### Q9：是否有现成的冷启动处理能力？

**基本没有，只有边界返回和零支持标记。**

已有：

- `BaseRecommender` 对未知/无历史用户返回明确 `reason`。
- `RecallDataset.supported_item_mask` / `cold_start_item_ids` 可识别 Train 无正反馈物品。
- ALS 对无 Train 正反馈物品的因子范数为 0（实际实验已验证），不会给出虚假相似度。
- 测试覆盖未知用户、空候选、无邻居、全部已看、冷启动物品等边界。

缺失：

- 无历史用户仍会被 `BaseRecommender` 直接短路；当前 `PopularRecommender` 也继承这一
  短路，因此**不能在现有接口下直接作为无历史用户的 Popular 兜底**。
- 没有 `Popular`/catalog fallback 策略层。
- 没有基于电影目录字段（title/genre/year）的内容侧推荐；`movies.parquet` 元数据尚未
  用于冷启动物品推荐。
- 没有低活跃用户的候选不足/源失败降级链。
- 没有策略级 `fallback_used` / `fallback_reason`。

### Q10：当前测试是否覆盖异常输入、空候选集、模型缺失、策略降级等情况？

已有 370 项测试全部通过，覆盖：

- 空候选、单用户/单物品、未知用户、无历史、全部已看、候选不足。
- 冷启动物品无假分数。
- 模型保存/加载；加载缺失模型报错。
- 召回源无邻居、空候选。
- 特征缺失、固定特征顺序、时间窗口/未来特征泄漏。
- Batch 5 全局窗口和候选负采样。
- Metrics @10/@20、用户分层、候选池 Recall。

**未覆盖**：

- 用户状态分类和阈值边界；
- 策略路由/降级；
- Popular fallback 对无历史用户的实际执行；
- 单路召回源异常、全路异常、Ranker 加载失败后的策略降级；
- 统一工作流阶段 trace；
- MMR/多样性；
- 策略实验脚本；
- 推荐结果统一结构。

## 4. 当前数据与时间边界

Batch 5 已实现全局滚动窗口：

```text
history       = Train[timestamp < global_cutoff]
label_window  = Train[global_cutoff, global_cutoff + 90d)
```

8 个 cutoff：0.10–0.80；每个 cutoff 对全用户统一。训练候选和特征只来自对应 history。
Window 边界断言位于 `src/ranking/dataset.py:158`；测试位于
`tests/test_ranking_dataset.py`、`tests/test_ranking_leakage.py`。

实际训练数据：

- 539 个用户组；
- 40,567 样本；
- 正 10,813 / 负 29,754；
- 8 个窗口中每个用户可能在不同窗口产生样本。

Validation 仅用于完整 Train 召回后的评估；Test 未加载。Batch 5 的候选池 Recall 为
0.576777；482 个有 Validation 正反馈的用户在候选池中没有正样本，这是策略/排序上限
的重要约束。

**Batch 6 必须继续只使用 Train 历史识别用户状态和构建策略特征，不能使用
Validation/Test 标签。**

## 5. 当前缺失能力与建议修改范围

### 5.1 需要新增

```text
src/strategy/
├── base.py           # BaseRecommendationStrategy
├── context.py        # RecommendationContext
├── result.py         # RecommendationResult / RecommendedItem
├── config.py         # strategy.yaml 加载与校验
├── router.py         # 基于 UserState 的规则路由
├── pipeline.py       # recall -> fusion -> rank -> filter -> rerank -> topK
├── filters.py        # 已看/业务过滤/去重共享逻辑
├── fallback.py       # Popular/catalog/结构化错误兜底
└── reranking/
    ├── base.py
    ├── mmr.py
    └── diversity.py
```

建议配置：

```text
configs/strategy.yaml
```

至少包含：

- `user_state.cold_start_max_history`
- `user_state.low_activity_max_history`
- 可用召回源
- 融合方式与权重
- ranker 名称/启停
- rerank 开关、MMR lambda
- fallback 顺序
- 每阶段超时/候选限制
- 实验路径

### 5.2 建议复用

- `RecallDataset`（`src/recall/data.py`）— Train-only 数据边界。
- `Popular/ItemCF/UserCF/ALS`（`src/recall/*.py`）— 已有算法实现。
- `rank_candidates` / fusion functions — 稳定排序与融合。
- `FeatureContext` / `FeatureBuilder` — 排序特征。
- `RankingService` — 排序模型统一接口。
- `RecallEvaluator` / metrics — 保持评估口径。
- `ExperimentTracker` — 实验记录。
- `build_global_windows` — 若需要训练 Batch 6 新 ranker，继续使用全局窗口。

### 5.3 建议修改边界

- 优先新增策略层，不重写 Batch 1–5。
- 抽取已看过滤/去重/Top-K 为共享 filters，但先用回归测试锁定 Batch 5 行为。
- 为 `PopularRecommender` 的“无历史用户”路径提供显式策略适配；不能通过伪造历史或
  绕过数据边界实现。
- MMR 相似度优先使用 Train-only ItemCF/ALS 相似度；无相似度的冷启动物品明确降级，
  不得用电影 ID 差值伪造相似度。
- 没有可信内容侧模型时，物品冷启动只能用目录 Popular/元数据规则并注明限制。

## 6. 风险与决策点

| 风险 | 说明 | 建议 |
|---|---|---|
| 候选池上限 | Candidate Pool Recall=0.5768；482 用户候选池无正样本 | 策略实验同时报告候选池 Recall 与 Top-K，不能把排序提升夸大为召回提升 |
| Ranker 训练用户有限 | 全局窗口只产生 539 个用户组 | 如实记录；不引入 Validation/Test 训练 |
| 无历史用户 | `BaseRecommender` 短路，Popular 也继承短路 | 在策略层增加显式 catalog/Popular fallback，独立测试 |
| 无内容冷启动 | 电影元数据存在但无内容模型 | 不虚构内容推荐；报告限制，后续阶段再实现 |
| 重复过滤逻辑 | 多个模块各自去重/排序 | Batch 6 提取共享 filters，回归锁定 |
| 无 HTTP API | 当前项目没有现成推荐 HTTP 接口 | 不在 Batch 6 凭空新增“兼容 API”；保持脚本接口 |
| MMR 相似度 | 仅 Train ItemCF 可用，候选稀疏 | 明确缺失/无邻居处理，和相关性指标一起报告 |
| 结果可追踪性 | 无 `RecommendationResult` / 阶段 trace | Batch 6 新建统一结构，不改变既有召回输出 |

## 7. 建议的 Batch 6 实施顺序（当前未执行）

1. **6.1**：`RecommendationContext`、`RecommendationResult`、`BaseRecommendationStrategy`、策略配置加载。
2. **6.2**：Train-only UserState 识别、Popular/catalog 冷启动、低活跃降级。
3. **6.3**：策略路由 + 多路召回/融合/排序/过滤/兜底工作流 + 阶段 trace。
4. **6.4**：基于 Train ItemCF 相似度的 MMR、多样性指标与四组对照。
5. **6.5**：策略实验、异常/降级测试、370 项回归、报告和 README。

每个子阶段必须单独验收并停止，不能跳步。

## 8. 审计结论

- 已有召回、ALS、融合、特征、排序、评估和实验记录基础可复用。
- 当前没有统一策略层、用户状态识别、冷启动兜底、MMR/多样性或端到端推荐结果结构。
- Batch 5 的全局时间窗口和 Train-only 边界完整；Batch 6 必须继续遵守。
- 当前测试基线 **370 passed**，没有发现 Batch 1–5 功能回退。
- 建议只新增策略层和重排模块，不重写 Batch 1–5，不修改历史实验口径。
- Batch 5 的 LightGBM 是二分类 `LGBMClassifier` 排序器，不是 LambdaMART/Group-wise LTR；
  Batch 6 不得改变这一事实描述。

**Batch 6.0 审计结束。未开始 Batch 6.1，等待下一步指令。**
