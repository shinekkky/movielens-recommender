# Batch 7.0 排序时间泄漏专项审计

**结论：Batch 5 的滚动训练样本通过逐样本时间边界审计；现有 LR / LightGBM 不能用于 8 个历史 cutoff 的严格回放。Batch 5 已发布的 Validation 指标也不是严格全局时间评估。Batch 6.2.4 没有使用这两个排序器，但其 8 个窗口共用完整 Validation 标签，不能解读为请求之后的推荐效果。**

## 1. 范围与判定口径

- **PASS**：代码或只读工件核对支持结论，适用范围在表中注明。**FAIL**：与严格 Point-in-Time Correctness（PIT）合同不符。**UNKNOWN**：现有证据不足；不等同于通过。
- 审计 Batch 2 切分与映射、Batch 5 候选/特征/训练/预测，以及 Batch 6.2.4 对照实验。保存实验：Batch 5 `915aec5ec14d4ede8e9bffd75f864e4f`；Batch 6.2.4 `a83001da7853420ba706bf3b7c7bb937`。
- 只读代码、现存 Train / Validation、训练样本、候选、元数据和指标；未打开 Test 数据或完整评分表，未反序列化模型，未重跑训练、评估脚本或 pytest。`738 passed` 是历史基线，不是本次运行结果。未清洗、改写或重切任何数据。
- 严格 PIT 的三个检查独立：① 请求 `t` 的特征与候选只使用 `timestamp < t` 的交互；② 训练样本的标签可事后观察，但用于请求 `t` 的模型只能用在 `t` 前已完成观察的训练样本；③ 请求的评估标签不能来自请求之前。Train/Validation 文件不同，不能替代这三项检查。

## 2. 数据时间边界

| 检查 | 判定 | 证据 |
|---|---|---|
| 原始离线切分是用户内时间切分，不是全局时间切分 | PASS（符合 Batch 2 定义） | [split.py：`sort_ratings` / `split_ratings`](../../src/data/split.py#L108-L178)：每个用户按时间与电影 ID 排序，以位置切分 80/10/10。现存相同用户的最早 Validation 没有早于其最后 Train；3,045 个用户两者同秒，共 5,836 条同秒 Validation，其中正反馈 3,374 条。记录顺序不等于严格秒级先后。 |
| Batch 5/6.2.4 直接读取 Test 或用 Test 评分构造特征 | PASS（未发现直接数据路径） | [Batch 5 入口](../../scripts/run_batch5_ranking.py#L121-L137)、[Validation 加载与调用](../../scripts/run_batch5_ranking.py#L262-L289)、[Batch 6.2.4 入口](../../scripts/run_batch6_2_4_evaluation.py#L122-L147)、[`RecallDataset.load`](../../src/recall/data.py#L102-L163)。现存 Train 历史及两个稀疏矩阵与 Train 行重建一致：797,758 条交互、469,250 条正反馈。映射轴例外见 F4；不要据此宣称完全没有 holdout 衍生信息。 |
| Batch 5 Validation 的全局时间先后 | **FAIL F2** | `build_validation_data` 使用全量 Train，时钟等于 Train 最大时间；`RecallEvaluator._build_relevant_sets` 不筛时间。见第 6 节。 |
| Batch 6.2.4 的窗口后 Validation 标签 | **FAIL F3** | `main` 把同一 `evaluator.relevant` 给所有窗口。见第 7、8 节。 |

Train 共 797,758 行，最后事件为 **2003-02-24 17:03:18 UTC**；Validation 共 99,692 行，时间范围为 **2000-04-25 23:42:28 至 2003-02-25 15:48:25 UTC**，其中 53,006 行评分 ≥4。后文统计中的时间筛选只用于核验、未改变任何已发布指标。

## 3. 排序样本审计

| 检查 | 判定 | 证据 |
|---|---|---|
| 样本入口、请求时钟与窗口独立性 | PASS | [`main`](../../scripts/run_batch5_ranking.py#L121-L168) 逐窗调用 [`build_window_training_data`](../../src/ranking/train_data.py#L56-L105)。请求时钟 `C = round(minTrain + q × (maxTrain−minTrain))`，`q` 是 Train 时间跨度的等距比例，不是交互数分位点；`prediction_time = C`。每窗重切历史、重建矩阵、召回器和特征上下文；后面只拼接行，不共享特征对象。依据 [ranking.yaml](../../configs/ranking.yaml#L11-L26)、[`build_global_windows`](../../src/ranking/dataset.py#L58-L117)、[`combine_window_training_data`](../../src/ranking/train_data.py#L107-L139)。 |
| 请求 candidates / 已看过滤 | PASS（交互快照）；严格目录见 F4 | [`build_source_recommenders`](../../src/ranking/candidates.py#L33-L89) 在该窗重新构造 Popular、ItemCF、UserCF 和 ALS，后者现场 fit；[`build_candidates`](../../src/ranking/candidates.py#L167-L238) 逐源取 Top-100、`exclude_seen=True`，按电影并集去重，先生成分数和名次，再打标签。保存的全部 40,567 条训练样本中，没有候选出现在同窗同用户历史；也未发现候选电影缺少该窗历史正反馈。 |
| 正样本、负样本和抽样 | PASS（Train 内 90 天观察题设） | [`build_global_windows`](../../src/ranking/dataset.py#L79-L98) 只纳入历史交互 ≥10 且标签窗正反馈 ≥1 的用户；[`build_candidates`](../../src/ranking/candidates.py#L239-L270) 对并集中命中 `label_positive` 的候选置 1，否则置 0，未把标签电影强塞入候选；[`sample_training_candidates`](../../src/ranking/sampling.py#L70-L106) 跳过没有正候选的用户，保留所有候选正样本、每用户以 seed 派生 RNG 无放回抽最多 3 倍负样本（不足则全取）。标签影响**训练样本入选**，不是预测特征。 |
| 保存样本粒度和重复 | PASS（本次） | [`TrainingDataset.frame` / `combine_window_training_data`](../../src/ranking/train_data.py#L46-L53)、[合并逻辑](../../src/ranking/train_data.py#L107-L139)：`candidate_id = user_id:movie_id` 与 `window_id` 同用。只读核验 40,567 行、10,813 正 / 29,754 负、539 个不同用户；`(window_id,candidate_id)` 无重复；忽略窗口后有 2,276 条重复键的后续出现，不能跨时间用 `candidate_id` 单键去重。 |

## 4. 标签时间边界

| 检查 | 判定 | 证据及影响 |
|---|---|---|
| 每窗历史、标签及重叠 | PASS | [`_window_end` / `build_global_windows`](../../src/ranking/dataset.py#L37-L80) `history: timestamp < C`，标签 `C ≤ timestamp < min(C+90d,maxTrain+1)`，评分 ≥4 为正；[`assert_window_boundary`](../../src/ranking/dataset.py#L158-L175) 校验三条边界。所有现存 8 窗均为完整 7,776,000 秒；`timestamp == C` 只允许进入标签。窗口自身历史与标签不重叠；上一窗口标签进入后续历史是信息已发生后的正常使用。 |
| 正负样本标签是否真按该窗构造 | PASS（工件对账） | 从保存样本的 `window_id` 与 `(user,movie)` 回查对应 Train 90 天切片：**40,567 条标签一致，0 条不符**；10,813 条正样本均有同窗 Train 事件。未来正标签是监督目标，不是泄漏；前提是其观察完成后才用于对外预测。 |
| “负”是否代表全量真实无正反馈 | PASS（仅指 Train 未观测正反馈）；超出此定义不成立 | `build_candidates:239–270` 依据 Train 窗口标签；只读回查发现 29,754 条负样本中 **563 条**在同一 `(user,movie)`、同一 90 天标签窗有 Validation 正反馈（其余 29,191 条未与该核验匹配，未检查 Test）。这是 Train-only 观察截尾，不是 Validation 被用于训练，也不能据此用 Validation 补标。影响是负类带观测噪声；模型分数不宜解释为完整事件流概率。 |
| 模型是否在标签成熟前被视为可用 | **FAIL F1**（用于历史回放时） | [`main`](../../scripts/run_batch5_ranking.py#L156-L218) 对八窗样本一次合并 fit；[`combine_window_training_data`](../../src/ranking/train_data.py#L107-L139) 没有目标请求时间过滤。最后入选正样本事件为 **2002-10-30 17:30:07 UTC**；考虑负样本需等待窗口结束，保守可用下界为 **2002-10-30 18:15:45 UTC**，还应计入数据可用/拟合时延。不能拿这个模型预测八个 cutoff 的请求。它不是用“整个 Train”逐行训练 LR，而是用八窗合并样本及各窗标签。 |

## 5. 全部 34 个特征的数据血缘

按 [`FEATURE_SPECS`](../../src/ranking/feature_schema.py#L28-L170) 原序。`H = Train[timestamp < C]`，`P = H[rating ≥4]`。时间结论针对 **Batch 5 滚动训练调用链**，不是对最终模型或 Batch 5 全量 Train 推断的背书。统计列直接由 `H` 算，不读全量矩阵；召回列读同窗重建的矩阵和候选。列表中 `PASS*` 表示交互时间血缘 PASS，严格目录存在 F4；带 `U1` 的行表示部分保存数值的独立血缘证据仍 UNKNOWN，公式及调用链判定不变。第 6 节 F2 适用于所有列在旧 Validation 请求解释下的时间合同；四个成对历史列在实存训练候选中为 0/NaN，不意味着这些列都实际含未来信息。

| # | 特征 | 数据来源 | 时间边界 | 是否存在泄漏 | 证据 |
|---:|---|---|---|---|---|
| 1 | `user_history_count` | 用户交互计数 | H | PASS | [features.py](../../src/ranking/features.py#L85-L110) |
| 2 | `user_positive_count` | 用户评分 ≥4 计数 | P | PASS | [features.py](../../src/ranking/features.py#L85-L113) |
| 3 | `user_positive_ratio` | 正反馈数 / 历史数 | H、P | PASS | [features.py](../../src/ranking/features.py#L96-L116) |
| 4 | `user_avg_rating` | 用户历史评分均值 | H | PASS | [features.py](../../src/ranking/features.py#L85-L94) |
| 5 | `user_history_recency_days` | C 减用户最近事件，按天 | H | PASS | [features.py](../../src/ranking/features.py#L93-L101) |
| 6 | `user_activity_level` | 历史数固定分桶 10/50（不是 Router 状态） | H | PASS | [features.py](../../src/ranking/features.py#L102-L119)、[配置](../../configs/ranking.yaml#L23-L26) |
| 7 | `item_history_count` | 电影交互计数 | H | PASS | [features.py](../../src/ranking/features.py#L67-L76) |
| 8 | `item_positive_count` | 电影评分 ≥4 计数 | P | PASS | [features.py](../../src/ranking/features.py#L77-L83) |
| 9 | `item_positive_ratio` | `(pos+s)/(history+2s)`，固定 `s=1` | H、P | PASS | [features.py](../../src/ranking/features.py#L143-L146)、[配置](../../configs/ranking.yaml#L23-L26) |
| 10 | `item_avg_rating` | 电影历史评分均值 | H | PASS | [features.py](../../src/ranking/features.py#L122-L134) |
| 11 | `item_popularity_rank` | 窗内全局正反馈数降序、电影 ID 打平；零支持不参排 | P | PASS | [features.py](../../src/ranking/features.py#L147-L155) |
| 12 | `item_recent_popularity` | 电影近 30 天交互数（不限正反馈） | `[C−30d,C)` | PASS | [features.py](../../src/ranking/features.py#L122-L137)、[窗口上界](../../src/ranking/dataset.py#L65-L69) |
| 13 | `item_in_history` | 电影历史数 >0 | H | PASS | [features.py](../../src/ranking/features.py#L130-L138) |
| 14 | `user_item_history_count` | 用户–电影对历史计数，未见为 0 | H | PASS | [features.py](../../src/ranking/features.py#L157-L165)、[缺失填充](../../src/ranking/features.py#L214-L217) |
| 15 | `user_item_last_interaction_gap_days` | C 减 pair 最近事件，未见为 NaN | H | PASS | [pair 聚合](../../src/ranking/features.py#L157-L165)、[gap](../../src/ranking/features.py#L218-L220) |
| 16 | `user_item_mean_rating` | pair 历史评分均值，未见为 NaN | H | PASS | [features.py](../../src/ranking/features.py#L157-L165)、[连接](../../src/ranking/features.py#L183-L190) |
| 17 | `user_item_seen_flag` | pair 历史数 >0 | H | PASS | [features.py](../../src/ranking/features.py#L215-L223) |
| 18 | `recall_source_count` | 命中候选的召回源数 | H、P；继承四源边界 | PASS* | [candidates.py](../../src/ranking/candidates.py#L242-L263) |
| 19 | `popular_rank` | Popular 正反馈热度排除已看后的名次 | P 计分、H 排除 | PASS | [popular.py](../../src/recall/popular.py#L68-L108) |
| 20 | `item_cf_rank` | ItemCF 过滤后的分数名次 | P 拟合和打分、H 排除 | PASS；U1 | [item_cf.py](../../src/recall/item_cf.py#L60-L99) |
| 21 | `user_cf_rank` | UserCF 过滤后的分数名次 | P 拟合和打分、H 排除 | PASS；U1 | [user_cf.py](../../src/recall/user_cf.py#L87-L127) |
| 22 | `als_rank` | ALS 因子点积分数过滤后的名次 | P 拟合、H 排除；全量轴 | PASS*；U1 | [als.py](../../src/recall/als.py#L191-L218)、[候选过滤](../../src/recall/candidate.py#L41-L69) |
| 23 | `popular_score` | 电影获得正反馈的不同用户数 | P | PASS | [数据计数](../../src/recall/data.py#L80-L87)、[popular.py](../../src/recall/popular.py#L42-L52) |
| 24 | `item_cf_score` | 用户历史正反馈种子电影的相似度加和 | P 同窗余弦、共现和近邻 | PASS；U1 | [item_cf.py](../../src/recall/item_cf.py#L60-L97)、[similarity.py](../../src/recall/similarity.py#L52-L118) |
| 25 | `user_cf_score` | 历史正反馈归一化用户余弦、近邻正反馈加权 | P；邻居缓存仅同一实例 | PASS；U1 | [归一化/邻居](../../src/recall/user_cf.py#L53-L85)、[加权](../../src/recall/user_cf.py#L94-L127) |
| 26 | `als_score` | 独立拟合的快照用户/电影因子点积 | P 拟合；全量轴 | PASS*；U1 | [新建并拟合](../../src/ranking/candidates.py#L69-L89)、[ALS fit](../../src/recall/als.py#L115-L147)、[点积](../../src/recall/als.py#L198-L218) |
| 27 | `weighted_fusion_score` | 同用户每源 Top-100 分数 min-max，再加权 | 同窗四源；无跨用户/窗口归一化 | PASS*；训练原值 U1 | [fusion.py](../../src/recall/fusion.py#L250-L299)、[归一化](../../src/recall/fusion.py#L92-L104) |
| 28 | `weighted_fusion_rank` | 加权融合在完整候选并集的名次 | 同窗四源 | PASS*；训练原名次 U1 | [融合排序](../../src/recall/fusion.py#L292-L299)、[候选记录](../../src/ranking/candidates.py#L231-L237) |
| 29 | `rrf_fusion_score` | 各源有候选时的 `1/(60+源名次)` 之和 | 同窗四源 | PASS* | [fusion.py](../../src/recall/fusion.py#L311-L342)、[配置](../../configs/config.yaml#L126-L127) |
| 30 | `rrf_fusion_rank` | RRF 在完整候选并集的名次 | 同窗四源 | PASS*；训练原名次 U1 | [fusion.py](../../src/recall/fusion.py#L344-L353)、[候选记录](../../src/ranking/candidates.py#L235-L237) |
| 31 | `popular_present` | Popular rank 或 score 非空 | 同窗 Popular | PASS | [features.py](../../src/ranking/features.py#L225-L234) |
| 32 | `item_cf_present` | ItemCF rank 或 score 非空 | 同窗 ItemCF | PASS；源数值 U1 | [features.py](../../src/ranking/features.py#L225-L234) |
| 33 | `user_cf_present` | UserCF rank 或 score 非空 | 同窗 UserCF | PASS；源数值 U1 | [features.py](../../src/ranking/features.py#L225-L234) |
| 34 | `als_present` | ALS rank 或 score 非空 | 同窗 ALS；全量轴 | PASS*；源数值 U1 | [features.py](../../src/ranking/features.py#L225-L234) |

只读交叉核对：全部 40,567 条训练行与 1,185,684 条 Batch 5 Validation 候选行的 17 个快照统计/成对列按各自旧调用的快照重算一致；Popular rank/score、source count/present 与 RRF score 也通过对应回算或内部一致性核对。完整 Validation 候选可从保存源列表重算两种融合的分数及名次；训练只保存采样后的子集，不能从它反推完整 weighted min-max 和原名次。特征表的 PASS 限于实际滚动调用链，不能把列名顺序检查当成时间校验。四个 pair 列在训练工件确为计数/标记全 0、时间差/均值全缺失；没有做特征优化。

## 6. LR / LightGBM 训练和推断边界

| 检查 | 判定 | 证据及影响 |
|---|---|---|
| 两个模型的 fit 输入 / 是否逐窗训练 | PASS（输入仅 Train）；**FAIL F1**（预测历史 cutoff 的可用性） | 批次入口只对合并后的 40,567 行分别拟合一次 LR、LightGBM；没有 8 套排序器。每窗独立 fit 的是召回 ALS，不是这两个排序器。两份模型元数据均记录 10,813 正 / 29,754 负、seed 42、`batch5-v1`。依据 [`main`](../../scripts/run_batch5_ranking.py#L156-L228)、[LR 元数据](../../artifacts/ranking/models/lr/metadata.json)、[LightGBM 元数据](../../artifacts/ranking/models/lightgbm/metadata.json)。 |
| 标准化、编码、特征选取 | PASS（无 Validation/Test 拟合） | [`BaseRanker._prepare_features` / `fit` / `predict_score`](../../src/ranking/base.py#L40-L85) 固定 34 列按名对齐，标签、ID、来源名不输入。LR [`_make_pipeline` / `_fit_model` / `_predict`](../../src/ranking/lr_ranker.py#L47-L82) 在训练 fit 常量填充、缺失指示、StandardScaler 与 LR，预测只 transform / predict。LightGBM [`_fit_model` / `_predict`](../../src/ranking/lightgbm_ranker.py#L47-L62) 用同一数值列拟合树与分箱，无 Validation `eval_set` 或早停；没有用 Validation 拟合编码/动态筛列。因 LR scaler 也用全部八窗行，不能只换历史特征就把旧 LR 变成 PIT。 |
| Validation 是否进入 fit 或每个用户的特征值 | PASS（不直接进入） | [`main`](../../scripts/run_batch5_ranking.py#L205-L218) 先 fit，[之后](../../scripts/run_batch5_ranking.py#L262-L289) 才读取 Validation；标签筛选评估用户、标记候选/计算指标。候选源列表和融合先生成，`label` 独立写入；[`ranker_lists`](../../src/ranking/evaluation.py#L63-L87) 按 `FEATURE_NAMES` 取列后预测。是否通过人工看报告调参属于 U3。 |
| 实际 Batch 5 Validation 有无严格全局请求时点与标签顺序 | **FAIL F2** | [`build_validation_data`](../../src/ranking/train_data.py#L143-L179) 用全量 Train 矩阵、全量 Train 历史，`prediction_time=max(Train.timestamp)`，[`FeatureContext.from_history`](../../src/ranking/features.py#L40-L83) 用 `<=`，实际含 1 条恰在该秒的 Train 事件。即使把请求移到该秒之后，仍有 **99,616 / 99,692** 条 Validation 在此之前；正反馈 **52,975 / 53,006（99.94%）** 在此之前，0 条同秒，只有 31 条在之后。若按早期 Validation 事件回放，其他用户后来的 Train 交互已进入全局热度、协同召回、ALS 及部分特征；**52,462** 条 Validation 正反馈还早于排序训练中最后一个已匹配的正事件。旧分数是用户内 holdout 且全量 Train 快照指标，不是全局时间泛化指标；污染对指标的净方向和大小未量化。 |
| 已保存模型能否在加载时证明训练边界 | **UNKNOWN U2**（历史二进制来源）；**FAIL F5**（没有强制拦截） | [`BaseRanker.save`](../../src/ranking/base.py#L101-L126)、[`LRRanker.load`](../../src/ranking/lr_ranker.py#L122-L145)、[`LightGBMRanker.load`](../../src/ranking/lightgbm_ranker.py#L87-L107) 保存/读取版本与计数，但没有训练窗口清单、标签完成时间、训练数据指纹和请求时间校验；[`RankingService.score_candidates`](../../src/ranking/service.py#L32-L50) 无时间输入。版本相同不是可安全用于任意请求的证据。 |

## 7. 八个窗口逐项核验

时间为 UTC，`Z` 表 UTC，日期后为时分秒。`H 最晚` 是实际最后一条用于该窗构建统计/候选的 Train 事件；窗口请求时点就是 `C`。`E` 是**训练**标签上界（不含），**不是**现有 Validation 上界。`正样本最晚` 从已保存标签回查得到；某窗 LR/LGBM 若使用该窗的负例，需保守等到 E。`成熟训练行` 为按现有八窗工件、只准 `E ≤ C` 时可用的前序样本量（未检查真实发布时延）。

| 窗口 | 请求 C | H 最晚 / 历史行数 | 训练标签 E | 本窗训练样本 / 正样本 | 正样本最晚 | 在 C 已成熟的训练行 | 旧合并模型是否可用于 C |
|---|---|---|---|---:|---|---:|---|
| q.10 | 2000-08-07 10:29:19Z | 2000-08-07 07:28:25Z / 248,248 | 2000-11-05 10:29:19Z | 9,002 / 2,690 | 2000-11-05 03:51:19Z | 0 | **FAIL F1**：10,813 正样本发生在 C 之后 |
| q.20 | 2000-11-18 21:53:05Z | 2000-11-18 21:52:56Z / 465,084 | 2001-02-16 21:53:05Z | 9,155 / 2,405 | 2001-02-16 20:31:27Z | 9,002 | **FAIL F1**：8,123 |
| q.30 | 2001-03-02 09:16:52Z | 2001-03-02 05:32:14Z / 767,853 | 2001-05-31 09:16:52Z | 7,871 / 2,036 | 2001-05-31 05:44:11Z | 18,157 | **FAIL F1**：5,718 |
| q.40 | 2001-06-13 20:40:38Z | 2001-06-13 15:33:58Z / 777,542 | 2001-09-11 20:40:38Z | 6,254 / 1,607 | 2001-09-10 21:19:11Z | 26,028 | **FAIL F1**：3,682 |
| q.50 | 2001-09-25 08:04:25Z | 2001-09-25 01:48:52Z / 784,979 | 2001-12-24 08:04:25Z | 2,901 / 727 | 2001-12-24 06:21:44Z | 32,282 | **FAIL F1**：2,075 |
| q.60 | 2002-01-06 19:28:12Z | 2002-01-06 11:49:59Z / 788,943 | 2002-04-06 19:28:12Z | 2,656 / 666 | 2002-04-06 19:09:24Z | 35,183 | **FAIL F1**：1,348 |
| q.70 | 2002-04-20 06:51:58Z | 2002-04-20 05:19:07Z / 792,641 | 2002-07-19 06:51:58Z | 1,664 / 416 | 2002-07-18 01:26:23Z | 37,839 | **FAIL F1**：682 |
| q.80 | 2002-08-01 18:15:45Z | 2002-08-01 03:39:21Z / 794,497 | 2002-10-30 18:15:45Z | 1,064 / 266 | 2002-10-30 17:30:07Z | 39,503 | **FAIL F1**：266 |

各窗 Train 历史/标签边界均 **PASS**；上表末列是对“把现有模型用于 C”的判定，不是说 Batch 5 或 6.2.4 实际做过八次排序器推断。旧模型训练数据的保守截止对所有 C 相同，均为 q.80 的 E；实际 Batch 5 的唯一 Validation 特征快照另在 2003-02-24。证据：[窗口构建](../../src/ranking/dataset.py#L65-L117)、[模型 fit](../../scripts/run_batch5_ranking.py#L156-L218)、[Batch 5 实验元数据](../../reports/experiments/batch5/experiment.json)、[Batch 6.2.4 汇总](../../reports/experiments/batch6_2_4/aggregate_summary.json)。

现有两批对照均使用完整 Validation 正反馈集合，实际全局标签日期为第 2 节所列区间；并没有逐窗的 Validation `[C,E)` 过滤。下表分母 53,006 是原始 Validation 正反馈行，不是不同用户数或候选命中数。最后两列只是**审计筛选**，没有重算推荐指标。

| 窗口 | 实际使用的 Validation 正反馈中 `timestamp < C` | 若筛到 `[C,E)` 的正反馈行 | 该筛选后的正反馈用户数 | 严格窗口评估 |
|---|---:|---:|---:|---|
| q.10 | 13,728 | 10,889 | 1,243 | **FAIL F3** |
| q.20 | 26,940 | 17,730 | 2,140 | **FAIL F3** |
| q.30 | 45,040 | 1,719 | 175 | **FAIL F3** |
| q.40 | 46,972 | 1,519 | 164 | **FAIL F3** |
| q.50 | 48,618 | 950 | 123 | **FAIL F3** |
| q.60 | 49,894 | 932 | 93 | **FAIL F3** |
| q.70 | 50,960 | 919 | 74 | **FAIL F3** |
| q.80 | 52,007 | 455 | 48 | **FAIL F3** |

八个 C 都没有恰等于 C 的 Validation 正反馈。后窗有效标签稀疏，不宜把按窗均值和按请求池化均值互换；不要为弥补样本量而启用 Test 或暗中改窗。

## 8. 已确认的问题与现有结果对照

| 编号 | 判定 | 文件、函数与具体原因 | 可能影响的实验结果 |
|---|---|---|---|
| F1 | **FAIL** | [Batch 5 `main`](../../scripts/run_batch5_ranking.py#L156-L228)、[`combine_window_training_data`](../../src/ranking/train_data.py#L107-L139)：全八窗合并拟合，没有按目标请求时点筛已成熟标签。即使只使用本窗训练样本拟合，再预测同一个窗的 C，也会使用该窗 90 天后的监督信息。 | 现有两个排序模型在 **8/8** 个 cutoff 均不可用；第 7 节已对保存样本逐窗确认未来正事件。不影响 Batch 6.2.4 的排序器权重，因为该批次没调用它们。 |
| F2 | **FAIL** | [`build_validation_data`](../../src/ranking/train_data.py#L143-L179)、[`FeatureContext.from_history`](../../src/ranking/features.py#L40-L83)、[`RecallEvaluator._build_relevant_sets`](../../src/evaluation/recall_evaluator.py#L136-L181)：以全量 Train 作为候选和特征快照，却评估未经全局时间过滤的 Validation。按严格同秒规则，快照还包含 `timestamp == prediction_time`。 | Batch 5 的 LR、LightGBM 以及同批全量 Train 召回基线均不具备严格 PIT 解释；不同模型受影响的程度未知，不应把旧分数当上线预测。 |
| F3 | **FAIL** | [Batch 6.2.4 `main`](../../scripts/run_batch6_2_4_evaluation.py#L144-L185)、[`RecallEvaluator._build_relevant_sets`](../../src/evaluation/recall_evaluator.py#L141-L181)、[`evaluate_window`](../../src/evaluation/router_pipeline.py#L504-L579)：历史随 C 更新，但所有方案每窗复用完整 Validation；标签既可能已发生，也可能在 90 天之外。同一用户的相同相关集被重复评分。 | 三方案在同窗仍按同一口径对照；旧指标可作为固定 holdout 重评分结果，不是窗口未来效果。冷启动收益、覆盖与命中结论需在新口径重新验证；不能直接外推。 |
| F4 | **FAIL（严格时点目录/轴）** | [Batch 2 `main`](../../scripts/run_batch2_split.py#L90-L110)、[`build_id_mappings` / `build_matrix_bundle`](../../src/data/matrices.py#L82-L101)、[矩阵构造](../../src/data/matrices.py#L142-L163)、[`build_global_windows`](../../src/ranking/dataset.py#L98-L117)：用户/电影 ID 轴由完整清洗评分表生成，所有窗继承。现存 3,706 个电影 ID 中 39 个不在 Train，23 个在 Train 和 Validation 均未出现。本次**未读取 Test 文件**。ALS [`fit`](../../src/recall/als.py#L115-L159) 的因子维度取自该矩阵，依赖库按维度初始化；[`_recommend_index`](../../src/recall/als.py#L198-L218) 对完整电影轴打分，候选辅助函数仅保证正分且未见，未显式限制目录可见性。 | 全量轴不是请求时点已知目录的证明，也不是 holdout 评分进入矩阵的证据。实存 Batch 5 训练和 Validation 候选均未发现无对应 Train 快照正支持的电影；不应据此推断轴变化对 ALS 因子、融合分数和排序指标无影响（U4）。 |
| F5 | **FAIL（边界不能由接口强制保证）** | [`FeatureContext.from_history` / `build`](../../src/ranking/features.py#L40-L83)、[接收候选列](../../src/ranking/features.py#L175-L250) 允许 `<=` 并信任传入数据，不查候选血缘；[`assert_window_boundary`](../../src/ranking/dataset.py#L158-L175) 只证实 frame 时间，不检查嵌套矩阵或召回器；[`RankingService.score_candidates`](../../src/ranking/service.py#L32-L50) 无请求时间门禁。 | 已审计的原始训练入口靠 `GlobalWindow.history` 的严格上界而通过。新调用方若误接全量 Train 召回、同秒行或过晚模型，即使 34 列 schema 完全匹配也不会被拒绝。 |

### Batch 5 与 Batch 6.2.4 能比较什么？

| 对照项 | 判定 | 现有证据与可比性 |
|---|---|---|
| Batch 6.2.4 是否运行 LR / LightGBM | **PASS：未运行** | [`build_window_schemes`](../../src/evaluation/router_pipeline.py#L372-L469) 生成 Popular、四路 RRF 与 Router；[`WindowFusionStrategy.recommend`](../../src/evaluation/router_pipeline.py#L244-L298) 复用 RRF，已经有召回排序，不是无序候选；没有独立学习排序。Router 的个性化分支用同一融合策略，热门分支用 Popular。 |
| 既有候选和用户集合 | **PASS：可确认差异** | Batch 5 在一个全量 Train 快照对 5,789 个 eligible 用户建四源并集，1,185,684 个候选、每用户中位数 200，全部有候选、482 人无正候选；全并集候选池 Recall 0.5768（[候选统计](../../reports/experiments/batch5/candidate_statistics.json)）。LR/LGBM 在并集打分，源基线只取该源，RRF 按融合分数排。Batch 6.2.4 的全量版使用同样 5,789 个用户，但每人跑八个 cutoff，即 46,312 请求/方案，候选来自各自时点（含冷启动空召回或热门兜底），支持电影集按窗变动（[汇总](../../reports/experiments/batch6_2_4/aggregate_summary.json)）。同一用户名单不代表同一请求或候选池。 |
| 直接以两个报告的指标差称为排序增益 | **FAIL：非可比实验（F2/F3）** | [Batch 5 指标](../../reports/experiments/batch5/metrics.csv) RRF/LR/LightGBM 的 R@10 为 0.079180/0.087048/0.083832；[Batch 6.2.4 指标](../../reports/experiments/batch6_2_4/overall_metrics.csv) RRF/Router 为约 0.0669/0.0711。两批复用 Recall、Precision、NDCG、HitRate 的指标定义，但聚合单位、快照、输出空列表、分层（Train 正反馈长度 vs 请求时点状态）以及 Coverage 窗内分母不同。旧数值只能描述各自协议，不能相减来归因排序增益。 |
| 直接把 Router 的最终 Top-K 喂给 Batch 5 ranker | **FAIL：输入不等价** | [`WindowFusionStrategy.recommend`](../../src/evaluation/router_pipeline.py#L244-L298) 返回截断后的 `RecommendationItem` 与召回贡献，非排前完整并集，也未保留四个融合列；[`PopularFallbackStrategy._build_popular_items`](../../src/strategy/fallback.py#L488-L552) 仅提供热门贡献。`BaseRanker._prepare_features` 缺列可填 NaN，不能因此称为同候选/同模型输入。若仅重排已有 Top-20，R@20 与 Coverage@20 在电影集合不变时不变，不能与整并集重排的收益混为一谈。 |

## 9. 未能确认的问题（UNKNOWN 不授予通过）

| 编号 | 判定 | 文件、函数与缺失证据 | 可能影响 |
|---|---|---|---|
| U1 | **UNKNOWN** | [`build_source_recommenders` / `build_candidates`](../../src/ranking/candidates.py#L33-L89)、[采样后保存](../../src/ranking/train_data.py#L46-L53)、[`main` 保存样本](../../scripts/run_batch5_ranking.py#L159-L191)：代码证明按窗构建，保存特征的内部一致性通过，但没有保留各窗 CF/ALS 拟合状态、完整训练候选和输入指纹。未重新拟合；不能独立追溯已存 CF/ALS 的每个 rank/score，也不能从采样后行恢复 weighted min-max 或原 weighted/RRF rank。 | 不能把训练工件的全部数值称为独立复现；依赖这些列的 LR/LGBM 输入血缘仍需新管线证明。 |
| U2 | **UNKNOWN** | [`BaseRanker.save`](../../src/ranking/base.py#L101-L126)、[`LRRanker.load`](../../src/ranking/lr_ranker.py#L122-L145)、[`LightGBMRanker.load`](../../src/ranking/lightgbm_ranker.py#L87-L107)：JSON 计数与保存样本吻合，但无 Train/候选、代码与二进制不可变绑定；没打开模型二进制。也没证据给出历史请求上的数据到达、标签延迟、拟合和发布时间。 | 实际模型最早可用时间可能晚于标签结束；不能靠版本名来迁移旧二进制，不能认证任意模型文件来源。 |
| U3 | **UNKNOWN** | [`create_ranker`](../../src/ranking/registry.py#L14-L35)、[Batch 5 `main`](../../scripts/run_batch5_ranking.py#L201-L275)：可证本次代码没有把 Validation 当 `fit` 输入，但不能从配置快照证明保存实验之前没有人工看 Validation 后选超参/模型/阈值。 | Validation 的选择偏差未知；不能把该结果称为未经选择的最终评估。 |
| U4 | **UNKNOWN** | [`build_global_windows`](../../src/ranking/dataset.py#L65-L117)、[`ALSRecommender.fit`](../../src/recall/als.py#L115-L159)、[`RecallDataset.load`](../../src/recall/data.py#L132-L163)：没有可信目录上架/可用时刻，也没有在快照本地轴重拟合的对照。已知轴是全量的（F4），但首次 Train 交互只能作为保守代理，不是电影真实上架时间。 | 严格目录口径可能缩小候选池，也可能改变 ALS 与融合的相对分数；影响方向与幅度未测。Train 外事件没有核验（Test 按约束封存）。 |

## 10. 修复方案对比（仅设计）

三个方案都要求**训练样本自己的历史只用其 `C_i` 前数据，且其标签在模型的预测请求之前已经成熟**。设 `label_end_i` 为负标签的保守可知时间，必要时加到达延迟；还必须保证模型拟合/发布结束早于评分。学得的任何预处理都和该模型一同遵守边界。

| 方案 | 时间正确性 | 计算成本 | 样本数量 | 可复现性 | 与现有结构兼容性 |
|---|---|---|---|---|---|
| A. 每个请求时点独立 fit | 以请求 `t` 为界使用已成熟样本；正确但不能用当前请求的未来标签。时间戳相同的请求可以共用同一合格模型。 | 最高；独立 fit 数随不同请求时点增长。当前回放只有 8 个不同 C；同刻复用时 A 在本实验近似 B。 | 可用截至 `t` 的全部成熟样本，最早仍可能为 0；异步更细时间粒度也不自动增加标签。 | 必须记录每个时点的快照、模型版本、发布时间及 seed；一般最难复盘。 | 现有 LR/LGBM 可以 fit，但数据集、候选特征、模型注册都需更细粒度。 |
| B. 每个滚动评估窗口独立 fit（累积前序成熟窗） | **推荐**。在 `C_j` 只合并 `label_end_i ≤ C_j` 且已可用的前序窗；不可拿窗 j 的样本训练该窗请求。验证标签另外以同窗 `[C_j,E_j)` 构造。 | 最多每种 7 次成功 fit（q.10 无成熟行）；可缓存每窗样本/召回快照，别为每用户重训。原 Batch 5 记录两模型各一次拟合约 0.36/1.21 秒，离线多数成本在候选与特征，不是此估算保证。 | 现有设计下成熟行 0→39,503；q.20 起累计样本；比只取上一窗稳定。 | 每窗固定 manifest、seed、排序规则与哈希；可定位是哪一窗引入新增训练信息。 | 复用 `GlobalWindow`、`WindowTrainingData`、`combine_window_training_data`、现有 ranker 和 34 列；新增 eligibility / manifest 与评估适配层即可。 |
| C. 严格历史截断后只训练一个统一模型 | 设固定模型时点 `T0`，仅使用已成熟到 `T0` 的窗口；**仅**对模型可用之后的请求成立。即使每条样本的历史都严格截断，若跨八窗 fit 后回放早期仍是 F1。 | 最低，训练一次，服务和归档简单。 | 固定样本数。例如取 q.20 为最早有效评估时点时至多 9,002 条（且需预留发布时延）；全八窗而坚持从 q.10 评分则成熟样本为 0。 | 固定单模型易复现，长期需重训策略；不能追溯训练之前的真实表现。 | 易复用现有合并流程，适合作为固定模型对照或后续部署，不适合作为覆盖八窗的唯一方案。 |

## 11. 推荐的 Batch 7.1 实施计划（未执行）

1. **先锁协议**：保留 Batch 2 80/10/10 和现有八个 cutoff；请求快照统一 `timestamp < C`，严格评估只用 Validation `[C,E)`（明确恰等于 C 放在目标侧），不再使用所有窗口共享的标签集。明确窗口级样本选择及目标外电影口径；分别报告无正标签请求、不可达标签和空结果，不能删困难请求来抬指标。没有可用的目录更新时间时，先用 Train 前缀电影 ID 或正支持集作保守方案，记录减少数量；若要使用固定目录，必须能证明在最早请求时已可用。
2. **实施 B 的训练与上线门禁**：每个训练样本新增请求时点、标签区间、标签成熟时间与快照 ID；记录输入快照、窗口列表、模型、34 列契约、参数和代码/数据指纹。对拟合和推断检查矩阵、候选、feature clock、模型完成时间一致；加拒绝不匹配的加载/打分校验。已有模型不得仅因版本匹配被视为合格。q.10 保留召回/Router；排序指标标记不可用，不默默补未来训练样本。发布时延不明确时同时标注离线“事件时间可用”假设。
3. **先验收时间测试，再跑对照**：测试同秒边界、不同用户未来事件、`C_i < C_j` 但 `E_i > C_j` 的样本、旧模型时间戳门禁、跨窗缓存键、未来电影更改、Validation 改标签不改预测，和 Test 不读取；测试 q.10 无模型、空列表、已看去除与候选同一性。保持用户状态阈值与模型超参不变，不提前调优。
4. **比较同一份请求和同一排前候选**：对合格窗，让 RRF、LR、LGBM共享四源候选、请求 C、已看集合、标签和 K；若做 Router 组合，单独报告共享个性化候选并固定热门兜底分支，不能把召回差与排序差混在一起。保留八窗的有效/不可用状态，分列覆盖、空结果、候选池 Recall、排序指标、请求量，并报告 8 窗全入口与有模型的共同子集，不混为一个均值。现有标签窗口中晚窗正反馈用户较少；把样本量一并报告，不把跨窗差异直接解释为排序进步。

**待审阅确认**：严格目录采用哪一种可用性定义；对无后续正反馈和不可达标签如何记账；q.10 是否接受“只服务、不输出排序对照”；以及是否将实际标签到达/模型发布时间作为额外门禁。审计到此停止，不开始 Batch 7.1。
