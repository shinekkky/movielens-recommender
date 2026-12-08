# Batch 7.1-B0：PIT 数据重建与小样本验证准备

**结论：设计要求已闭合，但正式效果评估仍 `BLOCKED`。** 旧召回器、旧 ID 轴和旧排序模型均不能直接复用；B1 只能按本文档重建 PIT 数据并做门禁测试，不得直接输出算法优劣结论。本批只读核查和设计，未训练、未评估、未生成账本文件、未修改既有代码/配置/数据/模型/实验产物、未读取 Test、未操作 RepoPilot。

## 0. 结论摘要

| 维度 | 结果 |
|---|---|
| 召回工件血缘 | 7 项全部完成审计；Popular/ItemCF/UserCF 的**交互值与输出**不受未来零支持列/行影响，但旧全量目录轴不能证明严格时点；ALS 的全量轴会改变因子维度/随机流与输出，属 **FAIL**；RRF 无训练、依赖源列表。所有旧工件仍不作为已验证输入，统一按 B1 重建。 |
| 用户/物品目录 | 已设计逐窗 `timestamp < C` 前缀目录；旧映射 6,040 用户 / 3,706 电影，前缀目录每窗不同；正支持白名单只由截止前 Train 正反馈生成。 |
| 34 个特征 | 定义级：17 个 A（直接历史）、17 个 B（依赖 PIT 召回）；C=0、D=0。旧保存值不因文件存在而被认可：A 列可重算，CF/ALS/加权融合列血缘仍 UNKNOWN。 |
| 两个账本 | 主账 **480** 请求（171 有正 / 309 无正，228 用户，摘要 `de5b…`）；Coverage 敏感性账 **1,291**（多 811，498 用户，摘要 `5584…`）；811 个额外请求**禁止**进入主相关性指标。 |
| 数据合同 | 训练样本、预测请求、成熟准入、同 X/y、RRF 不训练、Validation 不拟合、Test 不加载均已定义。 |
| 阻塞项 | 正式效果结论 `BLOCKED`：需人工签核事件时间归档假设、Train 前缀目录代理、主账/Coverage 账分离。B1 实现可在这些假设下启动，但结果只能作为技术验证。 |

## 1. 召回工件血缘清单

**版本标识**：旧用户映射 `M_user=89a34480…5ebcad`（6,040 IDs，scope `all_user_ids_in_processed_ratings`）；旧物品映射 `M_item=6d734376…2ebc6e5`（3,706 IDs，scope `all_movie_ids_with_at_least_one_rating`）。两者均由[完整清洗评分表](../../src/data/matrices.py#L82-L101)生成，不是 Train 前缀。`generation_time` 若记 `UNKNOWN`，表示没有不可变的生产凭证；文件 mtime 与 JSON 里的 naive 本地时间相互矛盾（见 1.1）。`reproducible` 指“可从 Train 前缀和固定配置确定性地重建”，不是“旧文件已被验证”。

| artifact_name | source_data | source_time_boundary | training_window | generation_time | id_mapping_version | feature_dependencies | reproducible | pit_status |
|---|---|---|---|---|---|---|---|---|
| Popular | 窗口 `train_positive_matrix`（正反馈用户数）+ `train_interaction_matrix`（已看） | 交互值 `timestamp < C`；旧轴为全量 | 无训练，逐窗计数 | 各次 Batch 5/6.2.4 运行内重算；无独立持久化文件。Batch 5 `915aec…` 创建于 2026-12-03T20:59:59（naive local），模型 mtime 2026-12-03T13:01Z；逐窗精确时间 UNKNOWN | 旧 `M_user/M_item` | 无 | 是 | **PASS（值/输出）；UNKNOWN（严格目录轴）**：未来物品无正支持、不入选，排序值不受轴长度影响；旧轴仍不能证明时点目录 |
| ItemCF | 窗口 `train_positive_matrix` 的余弦/近邻 | 交互值 `< C`；旧轴为全量 | 无训练；`__init__` 用窗口矩阵建相似度 | 同上；无逐窗 artifact 记录 | 旧 `M_user/M_item` | 无 | 是 | **PASS（值/输出）；UNKNOWN（严格目录轴）**：未来物品为零列，不影响支持物品相似度；需局部轴重算证明 |
| UserCF | 窗口 `train_positive_matrix` 的归一化用户余弦/邻居 | 交互值 `< C`；旧轴为全量 | 无训练；逐窗实例 | 同上 | 旧 `M_user/M_item` | 无 | 是 | **PASS（值/输出）；UNKNOWN（严格目录轴）**：未来用户/物品为零行/列，不改变已知用户邻居的正反馈权重；需局部轴重算证明 |
| ALS | 窗口 `train_positive_matrix` 现场 `fit` | 交互值 `< C`；旧轴为全量，因子按全轴随机初始化 | 每窗独立 fit | 同上；`implicit` 拟合在运行内完成，无模型/时间戳凭证 | 旧 `M_user/M_item` | 无 | 是（需局部轴重拟合） | **FAIL（全轴改变因子维度/随机流与输出）/ PASS（输入值仅前缀）** |
| RRF 融合输入 | 同窗四源 `(movie_id, score, rank)` 列表 | 继承四源 `< C`；RRF 本身无时间参数 | 无训练 | 请求内即时计算；Batch 5 保存列是派生值 | 旧 `M_user/M_item` | 无 | 是（从重建源列表） | **PASS（条件于重建源）/ UNKNOWN（旧保存列）** |
| 用户 ID 映射 | 完整清洗评分表的全部 user_id | 无请求 cutoff，包含未来用户 | 全量 Batch 2 | `split_metadata.generated_at=2026-12-03T17:27:33`（naive local）；文件 mtime 2026-12-03T09:27:32Z | `M_user` | 无 | 是（前缀重建） | **FAIL（严格时点目录）** |
| 物品 ID 映射 | 完整清洗评分表的全部已评分 movie_id | 无请求 cutoff，含仅在 Validation/后续/封存分区出现的电影 | 全量 Batch 2 | 同上 | `M_item` | 无 | 是（前缀重建） | **FAIL（严格时点目录）** |

补充审计（旧保存工件，不是召回算法本身）：

| artifact | 证据 | pit_status / 复用决定 |
|---|---|---|
| `artifacts/ranking/datasets/training_dataset.parquet` | 40,567 行、10,813 正、29,754 负；八窗合并后按窗采样；`(window_id,candidate_id)` 唯一 | **FAIL（合并未来标签）**；只作旧计数参考，禁止训练 |
| `artifacts/ranking/datasets/validation_candidates.parquet` | 1,185,684 行、5,789 用户、全 Train 快照；含全部 Validation 标签候选 | **FAIL（全 Train 推断）**；禁止作 PIT 预测输入 |
| `artifacts/ranking/models/{lr,lightgbm}` | 各 40,567 行训练，`feature_version=batch5-v1`；无训练窗口清单/成熟时点/输入指纹 | **FAIL（8/8 cutoff 不可用）**；禁止作为默认模型 |
| `artifacts/ranking/features/training_feature_stats.json` | 29,008 bytes；记录特征统计，不记录逐行来源 | **UNKNOWN**；只能作诊断 |
| `artifacts/ranking/features/validation_feature_stats.json` | 1,185,684 行、34 列；全 Train 快照 | **UNKNOWN/FAIL**；不作 PIT 依据 |
| 旧模型二进制 | `model.bin` 大小 4,705 / 693,092 bytes；未加载 | **UNKNOWN（血缘）**；本次未使用 |

### 1.1 工件生成时间与时区

`split_metadata.json` 的 `generated_at` 是 **naive 本地时间**（2026-12-03T17:27:33），对应文件 mtime **2026-12-03T09:27:32Z**，相差 8 小时；Batch 5 `created_at=2026-12-03T20:59:59` 对应模型 mtime 13:01Z，也是 +8 小时。历史请求 cutoff 使用 epoch 秒，不受该显示时区影响；但“工件何时生成”的精确 UTC 凭证 **UNKNOWN**。新 manifest 必须写 UTC ISO 8601 带 `Z` 和 epoch，禁止 naive 本地时间。

## 2. 用户/物品历史目录设计

```text
history_k   = Train rows with timestamp < C_k
user_catalog_k = sorted unique user_id in history_k
item_catalog_k = sorted unique movie_id in history_k
support_k   = sorted unique movie_id in history_k where rating >= 4
              and distinct positive user count >= min_positive_users (=1)
candidate_axis_k = support_k          # 召回器/融合/RRF 的输出轴
feature_axis_k   = item_catalog_k     # 17 个快照统计的特征轴
```

- **首次出现时间**：用户 `first_train_time(u)=min timestamp` over Train rows；物品同理。`< C_k` 才进入目录。不使用 Validation/Test 时间。
- **映射生成**：对前缀唯一 ID 升序排序，连续编码；用户轴 `user_catalog_k`，物品轴 `item_catalog_k`；映射版本记为 `pit-catalog-v1:{sha256(sorted ids)}`。内部索引只在本窗有效，不跨窗复用；连接键一律原始 ID。
- **正支持白名单**：仅由 `history_k` 中评分 ≥4 的不同用户计数生成，与 [`PopularRecommender`](../../src/recall/popular.py#L42-L52) 的 `positive_counts >= min_positive_users` 一致；**不得**读取 Validation 正反馈。
- **未进入目录的 ID**：不建行/列，不生成候选；Validation 标签若指向目录外电影，保留在 `G` 并记为未命中，不删除分母。
- **新用户/新物品**：在其首次 Train 事件所在的后继窗口进入目录；不回填更早窗口。物品若进入 `item_catalog_k` 但无正支持，仍可用于历史计数/已看过滤，但不得成为候选；ALS/CF 必须在**截断 Top-100 前**限定在 `support_k`，不能先取全轴 Top-100 再后过滤。
- **编码维度**：34 个排序特征维度不变；矩阵用户/物品维度与 ALS 因子形状随窗变化；LR/LightGBM 输入仍为固定 34 列。禁止跨窗复用内部索引或模型矩阵形状。

逐窗只读核查（旧映射 6,040 用户 / 3,706 电影；Train 全量 6,040 / 3,667 电影；39 个映射电影从不出现在 Train，其中 16 个出现在 Validation、23 个 Train/Validation 均无）：

| 窗口 | cutoff C | 用户目录 | 物品目录 | 正支持物品 | 排除用户数 | 排除物品数 | 排除物品中从不入 Train / 后续才入 |
|---|---|---:|---:|---:|---:|---:|---:|
| W01 `global_q0.10` | 2000-08-07 10:29:19Z | 2,063 | 3,341 | 3,068 | 3,977 | 365 | 39 / 326 |
| W02 `global_q0.20` | 2000-11-18 21:53:05Z | 3,777 | 3,540 | 3,333 | 2,263 | 166 | 39 / 127 |
| W03 `global_q0.30` | 2001-03-02 09:16:52Z | 6,035 | 3,653 | 3,445 | 5 | 53 | 39 / 14 |
| W04 `global_q0.40` | 2001-06-13 20:40:38Z | 6,036 | 3,654 | 3,449 | 4 | 52 | 39 / 13 |
| W05 `global_q0.50` | 2001-09-25 08:04:25Z | 6,037 | 3,657 | 3,451 | 3 | 49 | 39 / 10 |
| W06 `global_q0.60` | 2002-01-06 19:28:12Z | 6,038 | 3,660 | 3,459 | 2 | 46 | 39 / 7 |
| W07 `global_q0.70` | 2002-04-20 06:51:58Z | 6,039 | 3,665 | 3,462 | 1 | 41 | 39 / 2 |
| W08 `global_q0.80` | 2002-08-01 18:15:45Z | 6,039 | 3,665 | 3,463 | 1 | 41 | 39 / 2 |

“排除用户/物品”= 旧映射减去该窗目录，不是从请求名单删除。W01 的 365 个排除物品中，39 个从未在 Train 出现（16 个在 Validation、23 个两边都没有），326 个在后续窗口才出现。旧映射的 39 个 Train 外电影正是全量轴不能作为严格时点目录的直接证据。

## 3. 34 个特征的 PIT 状态

按 [`FEATURE_SPECS`](../../src/ranking/feature_schema.py#L28-L170) 原序。`H_k = history_k`，`P_k = H_k[rating>=4]`。**定义级分类**：A = 仅用 `H_k` 可直接重建；B = 依赖本窗 PIT 召回工件；C = 需重新设计/实现；D = 无法证明来源。**旧工件证据**：Batch 7.0 对旧保存行的独立回算结果，不等于获准复用。

| # | 特征 | 定义与数据来源 | 所需历史 | 生成/依赖 | 用户未来交互 | 可按窗重建 | 定义级 | 旧工件证据 |
|---:|---|---|---|---|---|---|---|---|
| 1 | `user_history_count` | `H_k` 中用户交互数；缺失 0 | `H_k` | [features.py](../../src/ranking/features.py#L85-L110)；依赖用户轴 | 否 | 是 | **A PASS** | PASS（可重算） |
| 2 | `user_positive_count` | `P_k` 用户正反馈数；缺失 0 | `H_k/P_k` | [同上](../../src/ranking/features.py#L85-L113) | 否 | 是 | **A PASS** | PASS |
| 3 | `user_positive_ratio` | 2/1；分母 0 取 0 | `H_k/P_k` | [同上](../../src/ranking/features.py#L96-L116) | 否 | 是 | **A PASS** | PASS |
| 4 | `user_avg_rating` | `H_k` 用户评分均值；无历史 NaN | `H_k` | [同上](../../src/ranking/features.py#L85-L94) | 否 | 是 | **A PASS** | PASS |
| 5 | `user_history_recency_days` | `(C−用户最近事件)/86400`，下限 0 | `H_k` | [同上](../../src/ranking/features.py#L93-L101) | 否 | 是 | **A PASS** | PASS |
| 6 | `user_activity_level` | 历史数固定分桶 10/50 | `H_k` | [同上](../../src/ranking/features.py#L102-L119) | 否 | 是 | **A PASS** | PASS |
| 7 | `item_history_count` | `H_k` 中物品交互数 | `H_k` | [同上](../../src/ranking/features.py#L67-L76) | 否 | 是 | **A PASS** | PASS |
| 8 | `item_positive_count` | `P_k` 中物品正反馈数 | `P_k` | [同上](../../src/ranking/features.py#L77-L83) | 否 | 是 | **A PASS** | PASS |
| 9 | `item_positive_ratio` | `(pos+s)/(history+2s)`，`s=1` | `H_k/P_k` | [同上](../../src/ranking/features.py#L143-L146) | 否 | 是 | **A PASS** | PASS |
| 10 | `item_avg_rating` | `H_k` 物品评分均值；无历史 NaN | `H_k` | [同上](../../src/ranking/features.py#L122-L134) | 否 | 是 | **A PASS** | PASS |
| 11 | `item_popularity_rank` | `P_k` 正支持数降序、ID 升序；无支持 NaN | `P_k` | [同上](../../src/ranking/features.py#L147-L155)；依赖物品轴 | 否 | 是 | **A PASS** | PASS（值）；旧全量轴语义 FAIL |
| 12 | `item_recent_popularity` | `[C−30d,C)` 物品交互数 | `H_k` | [同上](../../src/ranking/features.py#L122-L137) | 否 | 是 | **A PASS** | PASS |
| 13 | `item_in_history` | 7>0 指示 | `H_k` | [同上](../../src/ranking/features.py#L130-L138) | 否 | 是 | **A PASS** | PASS |
| 14 | `user_item_history_count` | 用户–物品对 `H_k` 计数，未见 0 | `H_k` | [同上](../../src/ranking/features.py#L157-L165) | 否 | 是 | **A PASS** | PASS；语义上候选排除已看后恒 0 |
| 15 | `user_item_last_interaction_gap_days` | `(C−pair 最近事件)/86400`，未见 NaN | `H_k` | [同上](../../src/ranking/features.py#L157-L165) | 否 | 是 | **A PASS** | PASS；候选排除已看后恒 NaN |
| 16 | `user_item_mean_rating` | pair 历史评分均值，未见 NaN | `H_k` | [同上](../../src/ranking/features.py#L157-L165) | 否 | 是 | **A PASS** | PASS；候选排除已看后恒 NaN |
| 17 | `user_item_seen_flag` | 14>0 | `H_k` | [同上](../../src/ranking/features.py#L215-L223) | 否 | 是 | **A PASS** | PASS；候选排除已看后恒 0 |
| 18 | `recall_source_count` | 命中候选的源数 | `H_k/P_k` + 四源 | [candidates.py](../../src/ranking/candidates.py#L242-L263)；依赖召回 | 否 | 是（需重建四源） | **B PASS\*** | PASS（内部一致；上游 U1） |
| 19 | `popular_rank` | Popular 正反馈热度、排除已看后的名次 | `P_k/H_k` | [popular.py](../../src/recall/popular.py#L68-L108) | 否 | 是 | **B PASS\*** | PASS（可回算） |
| 20 | `item_cf_rank` | ItemCF 过滤后分数名次 | `P_k/H_k` | [item_cf.py](../../src/recall/item_cf.py#L70-L99) | 否 | 是 | **B PASS\*** | **UNKNOWN**（旧拟合/轴） |
| 21 | `user_cf_rank` | UserCF 过滤后分数名次 | `P_k/H_k` | [user_cf.py](../../src/recall/user_cf.py#L87-L127) | 否 | 是 | **B PASS\*** | **UNKNOWN** |
| 22 | `als_rank` | ALS 因子点积过滤后名次 | `P_k` | [als.py](../../src/recall/als.py#L191-L218)；依赖局部轴 | 否 | 是（局部轴重拟合） | **B PASS\*** | **FAIL/UNKNOWN**（全量轴） |
| 23 | `popular_score` | 物品正反馈不同用户数 | `P_k` | [data.py](../../src/recall/data.py#L80-L87) / [popular.py](../../src/recall/popular.py#L42-L52) | 否 | 是 | **B PASS\*** | PASS |
| 24 | `item_cf_score` | 用户历史正反馈种子相似度加和 | `P_k/H_k` | [item_cf.py](../../src/recall/item_cf.py#L60-L97)；[similarity.py](../../src/recall/similarity.py#L52-L118) | 否 | 是 | **B PASS\*** | **UNKNOWN** |
| 25 | `user_cf_score` | 归一化用户余弦、邻居正反馈加权 | `P_k` | [user_cf.py](../../src/recall/user_cf.py#L53-L127) | 否 | 是 | **B PASS\*** | **UNKNOWN** |
| 26 | `als_score` | 用户/物品因子点积 | `P_k` | [als.py](../../src/recall/als.py#L115-L147,198-L218) | 否 | 是（局部轴） | **B PASS\*** | **FAIL/UNKNOWN** |
| 27 | `weighted_fusion_score` | 同用户每源 Top-100 min-max 后加权 | 四源 | [fusion.py](../../src/recall/fusion.py#L92-L104,250-L299) | 否 | 是 | **B PASS\*** | **UNKNOWN**（采样后不可复原） |
| 28 | `weighted_fusion_rank` | 加权融合在完整并集名次 | 四源 | [fusion.py](../../src/recall/fusion.py#L292-L299) | 否 | 是 | **B PASS\*** | **UNKNOWN** |
| 29 | `rrf_fusion_score` | 各源 `1/(60+rank)` 之和 | 四源 | [fusion.py](../../src/recall/fusion.py#L311-L342) | 否 | 是 | **B PASS\*** | PASS（由保存源名次回算） |
| 30 | `rrf_fusion_rank` | RRF 在完整并集名次 | 四源 | [fusion.py](../../src/recall/fusion.py#L344-L353) | 否 | 是 | **B PASS\*** | PASS（相对次序） |
| 31 | `popular_present` | Popular rank/score 非空 | `P_k` | [features.py](../../src/ranking/features.py#L225-L234) | 否 | 是 | **B PASS\*** | PASS |
| 32 | `item_cf_present` | ItemCF rank/score 非空 | `P_k` | 同上 | 否 | 是 | **B PASS\*** | PASS（内部一致；上游 U1） |
| 33 | `user_cf_present` | UserCF rank/score 非空 | `P_k` | 同上 | 否 | 是 | **B PASS\*** | PASS（内部一致；上游 U1） |
| 34 | `als_present` | ALS rank/score 非空 | `P_k` | 同上 | 否 | 是 | **B PASS\*** | **FAIL/UNKNOWN**（全量轴） |

`PASS*` = 前提是 B1 按第 2 节重建 PIT 召回与局部轴；不是旧保存列自动通过。定义级 **C=0、D=0**，因为 34 个定义都能映射到现有代码；但旧保存值中的 CF/ALS/加权融合列属于证据不完整的 D 级风险，不能作为 B1 输入。14–17 在“候选排除已看”任务中恒为 0/NaN，这是既有设计语义，不是 PIT 泄漏，也不在本批改造。

## 4. 两个独立 Validation 账本

**冻结对象是规则与摘要；本批不落盘文件**（遵守“只读核查与设计”）。B1 首步按相同规则确定性生成，摘要不一致即停止。

```text
request_id = f"W{window_index:02d}-U{user_id}"
MAIN_V1   = { (k,u) : user in history_k
                     and max_train_time(u) < C_k
                     and last_validation_time(u) >= E_k }
COV_EXT_V1 = MAIN_V1 ∪ { (k,u) : user in history_k
                     and no Train row in [C_k,E_k)
                     and last_validation_time(u) >= E_k }
AUDIT_ALL = all 42,064 (k,u) with user in history_k   # 不删除
```

- `last_validation_time` 缺省为 `-∞`；`E_k=C_k+7,776,000` 秒。所有时间 UTC，C 含、E 不含。
- 主账 **480** 请求 / **228** 不同用户 / 171 有正 / 309 无正；逐窗 41、79、109、87、72、49、25、18。摘要（排序后 request_id 换行拼接的 SHA-256）：**`de5b5baa8ff9a7411220939df798b6aa3cca642545fca6b6e745358f137c9749`**。
- Coverage 账 **1,291** 请求 / **498** 不同用户；逐窗 117、204、308、229、185、130、70、48。摘要：**`5584f04dcc05043119f14befd52745f485129ce1f51efdaec380debdc1344e92`**。
- 额外 811 个请求：逐窗 76、125、199、142、113、81、45、30；均无窗内 Train 行、无窗内 Validation 行，正反馈数 0，只能贡献 Coverage 曝光，**禁止进入主账的 Recall/Precision/NDCG/HitRate 分母**。主账仍为 480，不因 1,291 改变。
- 总审计账仍为 42,064；未进入任一完整账的 40,773 个请求保留状态与原因，不得删除。任何未来正反馈都不得用于入选/剔除请求。

账本字段（分别保存，禁止合并后回写主账）：

| 字段 | 说明 |
|---|---|
| `request_id` | `Wnn-U<user_id>`；同窗同用户唯一 |
| `ledger` | `MAIN_V1` / `COV_EXT_V1` |
| `window_id`, `user_id` | 原始 ID；用户 ID 不对外导出 |
| `request_time` | `C_k`（epoch 秒 + UTC ISO） |
| `inclusion_rule` | 上述规则编号及版本 |
| `inclusion_reason` | `conservative_complete` / `event_proof_complete` |
| `positive_status` | `HAS_POSITIVE` / `NO_POSITIVE` |
| `n_positive_labels` | 主账完整窗内 `G` 的大小；811 个额外请求为 0 |
| `main_eligible` / `coverage_eligible` | 布尔；811 个仅后者 |
| `observation_evidence` | 最后 Train / 最后 Validation 时间及不完整原因 |

## 5. 窗口级训练与预测数据合同

**训练样本（每个来源窗 i，只在 `E_i <= C_k` 时进入评估窗 k）：**

```text
training_sample = {
  request_time: C_i,
  user_id: original_id,
  candidate_item_id: original_movie_id,
  features: tuple[34] in FEATURE_NAMES order,
  label: 0|1,
  label_start: C_i,
  label_end: E_i,
  label_mature_time: E_i,
  source_window: "global_qX.XX",
  snapshot_id: sha256(window inputs),
  sample_key: (source_window, user_id, candidate_item_id)
}
```

准入：`label_mature_time <= C_k`；只允许来源窗 `i` 的成熟行；当前/未来窗口标签不得进入；同一窗内 LR 与 LightGBM 使用同一 `X,y`、同一行序、同一哈希；负例只在候选集内按既有 3:1 无放回抽样；标签正反馈来自来源窗 Train `[C_i,E_i)`，不是 Validation。W01 无成熟源窗，两个 ranker 均 `RANKER_UNAVAILABLE`。

**预测请求（主账，480）：**

```text
evaluation_request = {
  request_id,
  request_time: C_k,
  user_id,
  candidate_items: 同一 PIT 四源排前并集,
  feature_snapshot: 34 列 + candidate_set_hash + snapshot_id,
  label_observation_status: COMPLETE,
  label_interval: [C_k, E_k)
}
```

- 特征只使用 `timestamp < C_k` 的 `H_k`；候选只从 `candidate_axis_k = support_k` 生成，排除已看；RRF 用同一源列表与固定 `c=60`，不训练；LR/LightGBM 在同一 34 列矩阵上打分；Top-20 后按 K=10/20 评估。
- Validation 只在预测冻结后读取，**不参与拟合、标准化、编码、筛列、早停或调参**；Test 全程不加载。Coverage 敏感性请求单独读取，不能倒灌主账。

## 6. 重建方案与执行依赖（B1 步骤，未执行）

1. **前缀抽取**：只读 `data/split/train.parquet`，按 `timestamp < C_k` 生成 `history_k`；拒绝任何 Validation/Test 路径。
2. **双轴构建**：`user_catalog_k`、`item_catalog_k` 升序编码；`support_k` 由 `history_k` 正反馈生成。用 `dataset_from_frames` 建 `candidate_dataset_k`（movie axis=`support_k`，user axis=`user_catalog_k`，矩阵仅含 `support_k` 列/已看交集）；另建 `feature_context_k` 基于完整 `history_k` 与 `item_catalog_k`。两个轴通过原始 ID 连接，禁止内部索引跨轴复用。
3. **召回重建**：在 `candidate_dataset_k` 上新建 Popular/ItemCF/UserCF/ALS（ALS 现场 fit，固定配置）；因为轴已限定 `support_k`，Top-100 不会混入目录外或无正支持物品，不需要事后过滤。RRF 从同窗四源列表生成；记录 `snapshot_id`。**Popular 的适配例外**：若某用户在该投影交互矩阵中没有任何行（只与无正支持的物品交互），`BaseRecommender` 的 no-history short-circuit 会先返回空；该用户仍应获得热门推荐，适配层必须用 `top_items` + 完整 `history_k` 的已看集合服务，不得把空结果解释成无候选。ItemCF/UserCF/ALS 对无正支持用户返回 `no_positive_history` 是正确行为；不修改 `BaseRecommender`。
4. **特征重建**：`FeatureContext.from_history` 用 `history_k` + `item_catalog_k` 生成 17 个快照特征；`FeatureBuilder` 合并四源/融合列；严格 34 列顺序、类型和缺失语义；禁止读取旧 `training_dataset.parquet`/`validation_candidates.parquet`。
5. **标签与样本**：对来源窗 i 用 Train `[C_i,E_i)` 正反馈打标；只在候选并集内抽样；记录 `label_mature_time`；样本键唯一；不做跨窗 `candidate_id` 去重。
6. **模型训练**：评估窗 k 选择 `E_i <= C_k` 的来源窗，LR/LightGBM 各 fit 一次；W01 标不可用；保存 manifest/model metadata/哈希；旧二进制不加载。
7. **预测与评估**：主账 480 先冻结候选、特征和输出；RRF/LR/LGBM 同候选、同快照、同 K。Coverage 账 1,291 单独运行且只用于覆盖诊断；811 个额外请求不得进入相关性分母。
8. **门禁**：同秒 `C` 只入标签、不入历史；未来用户/物品不改变早期目录；未来窗标签不进入早期模型；ID 轴摘要一致；34 列 schema；`support_k` 在 Top-100 前生效；LR/LGBM 的 `X,y` 哈希一致；Validation 改标签不改变预测；Test 文件从未打开；账本摘要与上文一致。

依赖与风险：`RecallDataset` 的 `dataset_from_frames` 可构造局部轴，但 `user_history` 需与局部电影轴一致（建议空历史或只含 `support_k` 行；特征上下文另用完整 `history_k`）；`BaseRecommender` 对零历史/无正历史有短路，主账请求均有历史，但无正用户会返回空召回，必须按协议保留。ALS 局部轴重拟合会改变因子和分数，旧 ALS 分数不可作为基线。若实现中发现现有接口不能在 Top-100 前限定 `support_k`，则 B1 必须先新增只读适配层，不能后过滤冒充。

## 7. 未解决 UNKNOWN 与阻塞

| 编号 | UNKNOWN | 影响 | 处理 | 阻塞范围 |
|---|---|---|---|---|
| U1 | 旧 CF/ALS 逐值血缘、采样前 weighted 分数/名次 | 旧特征不可独立复现 | B1 从局部轴重建，旧文件只作计数参考 | 阻塞旧工件复用，不阻塞重建设计 |
| U2 | 封存分区真实最大事件、迟到记录、归档封板 | 39,720 个用户右端仍未知；1,291 依赖事件时间假设 | 人工签核事件时间归档；不宣称运营时间 | 阻塞正式效果结论；不阻塞 B1 实现 |
| U3 | 真实电影上架/可售目录时间 | Train 前缀电影目录只是保守代理 | 采用 `history_k` 曾交互电影 + `support_k` 白名单；不声称真实目录 | 若要求真实目录，B1 BLOCKED |
| U4 | 实际数据到达、标签成熟、模型拟合/发布时间 | 无法证明运营时间 PIT | 仅做事件时间离线回放，记录 `simulated_model_as_of` 和实际运行时间 | 阻塞运营时间声明 |
| U5 | 39,720 个请求的右端真实事件 | 主账仅 480；代表性受限 | 保留总审计账；不补录；Coverage 只加 811 个有事件证据者 | 阻塞主账扩大；不阻塞 480 技术验证 |
| U6 | 旧工件生成时间的 UTC 凭证 | manifest 时间不可完全追溯 | 新 manifest 一律 UTC ISO + epoch；旧时间只作观察值 | 不阻塞 B1，但旧产物不可作正式追溯 |
| U7 | 重建后的实际样本量、候选命中、模型是否两类齐全 | 成熟计数只是旧工件核查；W01 必无模型 | B1 实测并写 `RANKER_UNAVAILABLE`/原因 | 不阻塞设计；阻塞运行前必须核验 |
| U8 | `support_k` 前过滤的实现等价性 | 若只能后过滤，可能混入目录外 Top-100 | B1 先写门禁用例；不通过则停止 | 阻塞 B1 正式运行 |
| U9 | Popular 的用户投影交互为空时的短路 | 局部 `support_k` 轴会触发 `BaseRecommender` no-history 短路，热门被误判为空 | 适配层对这类已知用户直接 `top_items` + 完整历史已看过滤；不改核心 | 阻塞 B1 正式运行直至用例通过 |

**BLOCKED 项**：正式算法优劣/线上效果；旧模型/旧映射/旧训练/验证候选直接复用；将 1,291 当主相关性分母；未经签核的真实目录或运营时间声明。

## 8. 技术验证准入结论

| # | 准入条件 | 状态 |
|---:|---|---|
| 1 | 召回工件来源可追溯，或重建流程完整 | **PASS（设计）**；旧映射/ALS/排序器 FAIL，Popular/CF 值 PASS 但需重建证明，步骤第 6 节完整 |
| 2 | 用户/物品 ID 映射满足 PIT | **PASS（设计）**；旧映射 FAIL，局部轴方案明确 |
| 3 | 34 个特征均有明确状态 | **PASS**；17 A + 17 B，旧值证据分级 |
| 4 | 阻塞性 UNKNOWN 有处理方案 | **PASS（方案）**；U2/U3/U4 需人工签核，U6–U9 有门禁 |
| 5 | 8 个窗口训练数据合同明确 | **PASS**；成熟源窗、W01 不可用、同 X/y |
| 6 | 480 主账冻结 | **PASS（规则+摘要）**；文件在 B1 生成，摘要校验 |
| 7 | 1,291 Coverage 账独立冻结 | **PASS（规则+摘要）**；811 个禁止进入主账 |
| 8 | 指标分母与现有实现一致 | **PASS**；Recall/Precision/NDCG/HitRate/Coverage 按第 3 节；无正返回 None、候选无正记 0、不可用 null |
| 9 | Test 完全隔离 | **PASS（设计）**；B1 实施门禁待写 |
| 10 | 可生成逐请求/逐窗口可追溯记录 | **PASS（合同）**；manifest/账本/哈希 schema 已定义，实现待 B1 |

**准入：`CONDITIONAL` → 允许进入 B1 实施（重建、门禁、小样本技术验证），不允许进入正式效果评估。** 启动 B1 前需人工签核三项：①事件时间归档回放而非运营时间；②Train 前缀目录 + `support_k` 白名单；③主账 480 / Coverage 1,291 分离，811 个额外请求不进主相关性指标。若上述任一项不批准，B1 应停在数据重建与门禁测试，不得输出 7.1-B 实验结论。

**判定计数**：**PASS（设计级）**：7 项工件审计的证据字段已建立、34 项特征定义（17 A + 17 B）、2 个账本规则与摘要、8 个窗口合同、10 项准入清单的设计条件；**FAIL**：旧全量用户/物品映射、旧 ALS 全量轴、旧八窗合并排序器、旧训练样本/Validation 候选（均不得作为 PIT 输入）；**UNKNOWN**：U1–U9；**BLOCKED**：正式效果结论、旧工件/旧模型复用、1,291 进入主账、运营时间声明。设计级 C/D 特征为 0；旧保存值中的 CF/ALS/加权融合列仍按 D 级风险处理。

**执行记录**：工作区确认为 `算法/MovieLens-Recommender`；`git status` 仅显示本批与前两批新增报告，`git diff --exit-code` 确认未修改已跟踪文件。只读脚本仅访问 `data/split/train.parquet`、`validation.parquet` 的指定列、两个实验的窗口 JSON、映射/矩阵/训练样本的元数据与哈希；未打开 Test、未加载模型二进制、未训练、未运行正式评估或 pytest、未写账本文件。唯一新增本报告。停在 7.1-B0，等待人工审阅。
