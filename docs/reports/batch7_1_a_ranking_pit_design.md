# Batch 7.1-A：排序模型时点训练与评估设计

**设计与只读核查完成；Batch 7.1-B 准入：`BLOCKED`，等待人工审阅。**

## 1. 背景和范围

[Batch 7.0 审计](batch7_0_ranking_temporal_audit.md)确认：Batch 5 的逐窗样本历史和标签区间分离，但合并全部八窗拟合的 LR/LightGBM 不可用于任一历史 cutoff；旧 Batch 5 的全量 Train 推断快照与 Validation 不满足全局时序；Batch 6.2.4 未调用排序器，但未按请求时间裁剪 Validation 标签。本设计区分**样本特征可见时间、监督标签成熟时间、评估标签观察完整性**。不改变任何已有实验的口径、指标或结论，不与新实验直接算增益。

采用方案 B：每个评估窗口独立训练一对排序器，累积此前已成熟的 Train 样本。保留八个 cutoff、Batch 2 原切分、34 列 schema、召回与排序算法及现有超参。拟议的只读适配、重建及实验均留到获准的 7.1-B。本批只读取 MovieLens 工作区现有代码、配置、Train/Validation 和汇总工件，不读 Test，不跑训练或正式评估。

## 2. 时间定义与八窗边界

时间采用 UTC Unix 整秒；`90d = 90 × 86400 = 7,776,000` 秒，不按自然月、当地午夜或夏令时处理。`C_i` 是请求 cutoff：

```text
history_i               = {Train row : event_time < C_i}
label_start_i           = C_i                              # 包含
label_end_i             = C_i + 7_776_000                  # 排除
label_observation_end_i = label_end_i                      # 计划观察终点
label_mature_time_i     = label_observation_end_i
train_label_events_i    = {Train row : label_start_i <= event_time < label_end_i}
evaluation_request_time_k = C_k
```

恰在 `C_i` 的事件可以作标签，不能作特征；恰在 `label_end_i` 的事件不作本窗标签。无论正反馈是否提前出现，正负训练样本统一等观察期结束；最后一条事件和 `label_start` 都不是成熟时间。

[ranking.yaml](../../configs/ranking.yaml#L11-L21) 的 `q=.10… .80` 是 Train **时间跨度比例**；[`build_global_windows`](../../src/ranking/dataset.py#L37-L80) 用 `round(minTrain + q × (maxTrain − minTrain))`，并可能把标签上界截为 `min(C+90d,maxTrain+1)`。现有八窗均未截断；若将来发生截断，该训练窗不可用，不能提前成熟。另一个差异是 [`FeatureContext.from_history`](../../src/ranking/features.py#L40-L83) 内部允许 `<= prediction_time`；新适配层须先以 `< C` 切 Train，再从同一快照重建矩阵和特征，不依赖该函数替调用方保证严格上界。

`history_start` 为快照最早实际事件，八窗均为 **2000-04-25 23:05:32Z**；`history_end` 为最后实际事件，不是规则上界。`label_start=C`，`label_end=label_observation_end=label_mature_time=E`。末条标签期交互（不限评分）单列，不能用作 `E`。

| window_id | C / label_start（UTC / epoch） | history_end（UTC） | E / label_observation_end / maturity（UTC / epoch） | 末条 Train 标签期交互（UTC） | 现存样本 | 正 | 负 |
|---|---|---|---|---|---:|---:|---:|
| `global_q0.10` | 2000-08-07 10:29:19Z / 965644159 | 2000-08-07 07:28:25Z | 2000-11-05 10:29:19Z / 973420159 | 2000-11-05 09:02:01Z | 9,002 | 2,690 | 6,312 |
| `global_q0.20` | 2000-11-18 21:53:05Z / 974584385 | 2000-11-18 21:52:56Z | 2001-02-16 21:53:05Z / 982360385 | 2001-02-16 21:48:03Z | 9,155 | 2,405 | 6,750 |
| `global_q0.30` | 2001-03-02 09:16:52Z / 983524612 | 2001-03-02 05:32:14Z | 2001-05-31 09:16:52Z / 991300612 | 2001-05-31 05:47:23Z | 7,871 | 2,036 | 5,835 |
| `global_q0.40` | 2001-06-13 20:40:38Z / 992464838 | 2001-06-13 15:33:58Z | 2001-09-11 20:40:38Z / 1000240838 | 2001-09-11 18:45:43Z | 6,254 | 1,607 | 4,647 |
| `global_q0.50` | 2001-09-25 08:04:25Z / 1001405065 | 2001-09-25 01:48:52Z | 2001-12-24 08:04:25Z / 1009181065 | 2001-12-24 06:21:44Z | 2,901 | 727 | 2,174 |
| `global_q0.60` | 2002-01-06 19:28:12Z / 1010345292 | 2002-01-06 11:49:59Z | 2002-04-06 19:28:12Z / 1018121292 | 2002-04-06 19:09:24Z | 2,656 | 666 | 1,990 |
| `global_q0.70` | 2002-04-20 06:51:58Z / 1019285518 | 2002-04-20 05:19:07Z | 2002-07-19 06:51:58Z / 1027061518 | 2002-07-18 01:28:45Z | 1,664 | 416 | 1,248 |
| `global_q0.80` | 2002-08-01 18:15:45Z / 1028225745 | 2002-08-01 03:39:21Z | 2002-10-30 18:15:45Z / 1036001745 | 2002-10-30 17:30:07Z | 1,064 | 266 | 798 |
| 合计 | — | — | — | — | 40,567 | 10,813 | 29,754 |

核查：从 797,758 条 Train 行重算 C、历史与标签切片，核对计数、时间极值及八窗 90 天上界；与 [Batch 5 experiment.json](../../reports/experiments/batch5/experiment.json) 和 [Batch 6.2.4 aggregate_summary.json](../../reports/experiments/batch6_2_4/aggregate_summary.json) 一致。样本计数来自本地旧 `artifacts/ranking/datasets/training_dataset.parquet` 的 `window_id,candidate_id,label`，无重复复合键、无非二值标签；用 pandas 分组与 Arrow 读取加 `Counter` 两法交叉核对成熟正负数。现存工件未重写，计数不是对旧特征血缘的认证。

## 3. 窗口级训练规则及成熟样本数

```text
for each evaluation window k:
    source_windows = {i : Train_archive_covers_intended_horizon(i)
                           and label_mature_time_i <= C_k}
    rows = concat(verified_rebuilt_samples[i] for i in source_windows)
    require each row uses snapshot_i and only its own Train label interval
    require exact schema and unique (source_window_id, user_id, movie_id)
    if len(rows) == 0: both RANKER_UNAVAILABLE(NO_MATURE_SAMPLES)
    elif observed_labels != {0, 1}: both RANKER_UNAVAILABLE(INSUFFICIENT_CLASSES)
    else: fit independent LR_k and LightGBM_k on the same ordered X and y
```

`Train_archive_covers_intended_horizon` 验证**指定 Train 归档总体**的完整固定区间，不把 Train 当成某用户的全部真实事件；不得读取 Validation 为训练补标或选窗。正样本来自本窗候选与 Train 正反馈（评分 ≥4）交集，未观测到正反馈的候选才可按现有规则抽负例；继续使用历史 ≥10、标签正反馈 ≥1、候选内最多 3:1 的旧规则（[样本构建](../../src/ranking/train_data.py#L56-L105)、[抽样](../../src/ranking/sampling.py#L70-L106)）。每条样本记录 `source_window_id,sample_request_cutoff,label_start,label_end,label_observation_end,label_mature_time,snapshot_id` 和复合键；不按用户–电影键跨窗去重。两模型使用相同训练行、标签顺序和固定 seed 42；LR 的缺失指示和标准化、LightGBM 的分箱及任何编码/筛列都只 fit 本窗准入行。不用 Validation 拟合、早停、选模型、阈值或参数。两类齐全只是最低结构条件，不保证统计功效；预料之外的拟合错误须显式报告并阻止提交正式对照，不伪称样本不足或记零。

`W01`–`W08` 对应上表八窗。下表是**按旧工件核查的事件时间准入行数**，不是未来重建的实测样本，也不是对旧排序器的复用许可。正比例 `=positive_count/eligible_sample_count`，分母为零记 `null`。

| window_id | request_cutoff（UTC） | eligible_train_windows | eligible_sample_count | positive_count | negative_count | positive_ratio | ranker_available | unavailable_reason |
|---|---|---|---:|---:|---:|---:|---|---|
| `global_q0.10` | 2000-08-07 10:29:19Z | 无 | 0 | 0 | 0 | null | 否；两者 `RANKER_UNAVAILABLE` | `NO_MATURE_SAMPLES` |
| `global_q0.20` | 2000-11-18 21:53:05Z | W01 | 9,002 | 2,690 | 6,312 | 29.8822% | 现存计数达最低条件；正式 UNKNOWN | 待重建、核验和拟合 |
| `global_q0.30` | 2001-03-02 09:16:52Z | W01–02 | 18,157 | 5,095 | 13,062 | 28.0608% | 同上 | 同上 |
| `global_q0.40` | 2001-06-13 20:40:38Z | W01–03 | 26,028 | 7,131 | 18,897 | 27.3974% | 同上 | 同上 |
| `global_q0.50` | 2001-09-25 08:04:25Z | W01–04 | 32,282 | 8,738 | 23,544 | 27.0677% | 同上 | 同上 |
| `global_q0.60` | 2002-01-06 19:28:12Z | W01–05 | 35,183 | 9,465 | 25,718 | 26.9022% | 同上 | 同上 |
| `global_q0.70` | 2002-04-20 06:51:58Z | W01–06 | 37,839 | 10,131 | 27,708 | 26.7740% | 同上 | 同上 |
| `global_q0.80` | 2002-08-01 18:15:45Z | W01–07 | 39,503 | 10,547 | 28,956 | 26.6992% | 同上 | 同上 |

成熟窗由比较 `E_i <= C_k` 得出，不根据编号。W08 自己的 1,064 行不进入任何一窗训练；累积快照不可相加当唯一行数。W01 保留 Popular、Fusion/RRF、Router 请求与结果，按同一观察规则评估；LR/LGBM 指标为 `null`，记录不可用原因和受影响请求，不记 0，也不删窗。

**事件时间与实际可用性**：建议正式实验声明事件时间 PIT 回放。实际离线 `fit_completed_at_utc` 仅记录运行时间，不能拿 2026 年运行时钟和历史 C 比较，也不能冒称模型在 2000–2002 年实际发布。保留 `simulated_model_as_of=C_k`、`max_train_label_mature_time`；如果要求真实运营时间 PIT，必须另外证明所有标签的 `ingested_at <= fit_started_at <= model_available_at <= C_k` 及召回和特征当时可用。实际到达与发布证据是 UNKNOWN，不能以事件时间核查替代。

## 4. Validation 请求状态与分母

### 请求名单和完整观察

建议主协议：`requests_k = {(window_id,user_id) : user_id 在 Train[timestamp < C_k] 曾出现}`。冻结名单后才连 Validation。无历史条数或正反馈门槛、不从 Validation 未来活跃名单倒推请求。这是已知用户的**模拟请求**，不是线上日志；主协议中无零历史用户是名单定义，不代表没有真实冷启动。额外冷启动实验须有 C 时独立已知的请求/注册名单；没有就不以 Validation 名单替代，与本主协议分开。

[用户内 80/10/10 时间切分](../../src/data/split.py#L108-L178) 不保证某用户整个 `[C,E)` 都落在 Validation。建议对**归档评分流**采用可用 Train/Validation 证实的保守覆盖条件，而不是用全局最大 Validation 时间宣称每用户完整：

```text
complete(u,k) = archive_event_watermark >= E_k
                and max_train_timestamp(u) < C_k
                and user_has_validation_rows(u)
                and max_validation_timestamp(u) >= E_k
G(u,k) = distinct Validation movie_ids for u with C_k <= timestamp < E_k and rating >= 4
```

凭用户内排序，若最后 Train 严格早于 C，且 Validation 已观察到 E 或之后，就可证明归档中用户的 `[C,E)` 评分不会落入 Train 或未读的后段，恰等于 E 的评分在窗外。Train 同秒压线、缺右端证据、归档未封板均保守判不完整；这是充分条件，不等于证明用户一直在线、有曝光或整个真实活动均被记录。只在评估侧使用完整 Train 的**最后时间**判覆盖，不传给候选、状态或模型。不得读取 Test 补足右端，不把“没有观测到”误当“完整无正”。

完整请求的 `G` 保留窗口目录外、无历史正支持和没进候选的真实正反馈；不得从 Recall/NDCG 分母删除，另计 `outside_snapshot_catalog`、`without_snapshot_positive_support`、`not_retrieved`（可重叠）。观察不完整时仅保留已观测正反馈计数作诊断，不当正式标签。

### 多轴记账

```text
request_state = INCOMPLETE_LABEL_WINDOW            if not complete
                EVALUABLE_WITHOUT_POSITIVE         if complete and G is empty
                EVALUABLE_WITH_POSITIVE            otherwise
candidate_state = NOT_APPLICABLE                   if request_state != EVALUABLE_WITH_POSITIVE
                  NO_POSITIVE_IN_CANDIDATES        if shared_candidates ∩ G is empty
                  HAS_POSITIVE_IN_CANDIDATES       otherwise
model_state(window, scheme) = AVAILABLE | RANKER_UNAVAILABLE(reason)
```

| 状态 | Recall / Precision / NDCG / HitRate | Coverage 请求集合 | 是否留在原始请求与独立记账 |
|---|---|---|---|
| `EVALUABLE_WITH_POSITIVE` | 策略可用时进入；空推荐为 0。 | 是 | 保留，独立计数；可同时有候选无正/模型不可用。 |
| `EVALUABLE_WITHOUT_POSITIVE` | 不进入，四项 `null`，沿用[现有空相关集语义](../../src/evaluation/metrics.py#L39-L87)。 | 是，不依赖正标签。 | 保留，独立计数；候选正样本轴不适用。 |
| `INCOMPLETE_LABEL_WINDOW` | 不进入，即使观察到部分正反馈。 | 不进入；全请求覆盖若报，仅作单独诊断。 | 保留，计数并可多原因标记；可与模型不可用共存。 |
| `NO_POSITIVE_IN_CANDIDATES` | 进入有正且策略可用的分母，四项为 0；归因候选，不归因排序失败。 | 是（策略可用时）。 | 单独计数；空候选是其子情形，另标 `empty_candidate_pool`。 |
| `RANKER_UNAVAILABLE` | 仅该模型不进入，指标 `null`；RRF/Popular/Router 不受影响。 | 该模型无 Coverage 值。 | 保留窗口与请求；单独统计每模型不可用窗口及受影响请求。 |

前三类互斥且总和等于原始请求数；后两类是不同维度，不能相加为请求总数。记录不同用户数、请求数、条目数、各轴实际分母、候选无正、空列表与每个观察不完整原因。无完整请求或无目录分母时 Coverage 为 `null`；有完整请求且支持目录非空但可用策略全部返回空时为 0。

### 只读可行性核查（不是新评估结果）

基于 Train 797,758 行、Validation 99,692 行（其中评分 ≥4 共 53,006 行），假定归档事件时间覆盖已封板，试算主协议。`区间正反馈` 是全 Validation 的区间行数/用户数，未用请求名单与完整性筛选；其余为请求计数。不生成候选或计算推荐指标。

| 窗口 | 原始请求 | 区间正反馈行 / 用户 | 完整有正 | 完整无正 | 不完整 |
|---|---:|---:|---:|---:|---:|
| W01 | 2,063 | 10,889 / 1,243 | 15 | 26 | 2,022 |
| W02 | 3,777 | 17,730 / 2,140 | 31 | 48 | 3,698 |
| W03 | 6,035 | 1,719 / 175 | 34 | 75 | 5,926 |
| W04 | 6,036 | 1,519 / 164 | 30 | 57 | 5,949 |
| W05 | 6,037 | 950 / 123 | 26 | 46 | 5,965 |
| W06 | 6,038 | 932 / 93 | 19 | 30 | 5,989 |
| W07 | 6,039 | 919 / 74 | 11 | 14 | 6,014 |
| W08 | 6,039 | 455 / 48 | 5 | 13 | 6,021 |
| 合计（请求，非去重用户） | 42,064 | — | 171 | 309 | 41,584 |

共 **480 / 42,064（1.14%）** 完整。41,584 个不完整请求中，只缺 Train 上界证明 1,459、只缺 Validation 右端证据 39,720、两者都缺 405。即使 W02–W08 全部模型可用，共同比较最多 439 个完整请求，其中 **156 个有正反馈**；候选无正数量尚 UNKNOWN。该样本受右截尾和用户活跃影响，不能代表所有模拟请求或声称每窗稳健优劣。待确认是否接受这一窄总体、只做描述性对照；若不接受，应先另审不可改变旧切分、不得读 Test 的标签合同，不现场放宽。

## 5. RRF / LR / LightGBM 的统一对照

1. 每窗先冻结同一请求表、时点 Train 历史、已看集合、支持目录、候选和特征快照，再接 Validation；评估完整性不反馈给训练或预测。请求用户状态亦只看 `< C` 历史。
2. 在同一窗口对每个请求以 Popular/ItemCF/UserCF/ALS 各 Top-100 生成**排前完整并集**；按照同一时点目录过滤、去已看、去重。允许从时点正支持目录之外的已见物品取历史证据，但不可把目录外物品纳入输出；具体许可见第 6 节。三方案引用同一 `candidate_set_hash` 和 `feature_snapshot_id`；复用 [候选构造](../../src/ranking/candidates.py#L113-L238) 的公式和融合代码。A RRF 使用源名次，不拟合；B LR 与 C LightGBM 用同一 34 列矩阵打分，模型只见第 3 节训练行。三者都以分数降序、电影 ID 升序破同分，输出 Top-20 并切 Top-10。不使用某方案的最终 Top-K 作为另一方案候选，不注入正例或向排序分支追加热门补齐。
3. Popular、Router 单独保留作召回/路由诊断；其候选可不同，不并入纯排序增益。W01 也保留这些结果与 RRF。只有三方案都可用的窗口与相同请求进入配对排序汇总；另存全八窗的指标与可用性面板，不能把缺窗或 `null` 混进共同均值。
4. 沿用 [metrics.py](../../src/evaluation/metrics.py#L27-L118) 在 `K={10,20}` 的公式：Recall=`hits/len(G)`，Precision=`hits/K`（即使短列表），NDCG 是二值 DCG 对 `min(len(G),K)` 的理想 DCG，HitRate=`1[hits>0]`。四项按有正且完整的共同请求宏平均；候选池 Recall 同分母，使用全部共同候选，作为上界诊断。Coverage 的窗内分母为相同快照的 Train 正支持电影数，分子为完整请求 Top-K 的不同电影数；跨窗 Coverage 另报共同窗口的输出 ID 并集 / 支持目录并集，不能相加或与旧口径直接比较。有完整无正的请求只进入覆盖集合，不改精确率定义。
5. 每窗每方案记录 K、原始请求/去重用户/返回条目数、完整有正/无正/不完整请求数、空候选/空结果/候选无正、各指标分母、不可用模型和原因、成熟正负数与比例。冷启动扩展若将来获准单列；历史 Batch 5/6.2.4 数值只作协议背景。

## 6. ID 映射、召回和 34 列时点依赖

判定范围为现有 Batch 5 滚动训练路径，除非另注；`PASS` 是已证实的代码条件，**不等于旧工件获准复用**。完整逐列血缘见 [Batch 7.0 第 5 节](batch7_0_ranking_temporal_audit.md#5-全部-34-个特征的数据血缘)。

| 依赖 | 现有判定与可用时间 | 7.1-B 处理方案 |
|---|---|---|
| 用户 ID 映射 | **FAIL**：Batch 2 在处理完整评分集合时建立固定轴；各滚动窗沿用，用户首次何时可见不由映射保证。见 [`build_id_mappings`](../../src/data/matrices.py#L82-L101) / [Batch 2 入口](../../scripts/run_batch2_split.py#L90-L110)。 | 每窗仅从 `< C` Train 的唯一用户 ID 建轴，按原始 ID 确定性排序；用原始 ID 连接，不跨窗复用内部索引。独立冷启动清单不是轴输入。 |
| 电影 ID 映射 | **FAIL**：同上，使用完整评分集合而非当时目录；真实上架时刻 **UNKNOWN**。见 [窗口沿用全量轴](../../src/ranking/dataset.py#L98-L117)。 | 用 `< C` Train 曾交互电影作时点目录及轴；另定义正支持集合 `S_k={movie : window_train_positive_count(movie)>0}` 作候选及 Coverage 白名单。曾在历史出现但没有正支持的电影仍可参与历史计数/已看过滤，不得产出。此为保守代理，不等于真实可售目录；不读取全量映射补轴。 |
| Popular | **PASS**（交互截止）：统计仅取窗口 `train_positive_matrix`，使用 `< C` 正反馈人数；已看过滤用同窗交互矩阵。[实现](../../src/recall/popular.py#L42-L108)。 | 从窗口局部矩阵重建，禁止全量热榜；记录输入快照及支持集。 |
| ItemCF | **PASS**（代码交互截止），保存数值血缘 **UNKNOWN**：快照正反馈余弦/近邻，只有 `< C` 交互。见 [ItemCF](../../src/recall/item_cf.py#L60-L99)。 | 逐窗从局部正反馈矩阵重建相似度和候选，禁止全量相似度缓存。 |
| UserCF | **PASS**（代码交互截止），保存数值血缘 **UNKNOWN**：快照正反馈归一化、邻居及打分；缓存属同一实例。见 [UserCF](../../src/recall/user_cf.py#L53-L127)。 | 逐窗新建实例；缓存以快照 ID/源参数区分。 |
| ALS | **PASS**（代码只 fit `< C` 的正反馈值），**FAIL**（所用轴从未来获知）；旧因子血缘、局部轴对分数影响 **UNKNOWN**。见 [`fit`](../../src/recall/als.py#L115-L159) 与[打分](../../src/recall/als.py#L191-L218)。 | 用局部矩阵重新 fit，使用固定配置；适配层在源候选截断/排名前施加同一支持名单，不能让目录外电影占 Top-100 后再移除。若复用接口无法正确做到，先验证等价的有界取候选方案或报阻塞，不改原算法来强行通过。 |
| RRF / 加权融合输入 | **PASS**（代码交互截止）：由同窗四源列表、确定性规则和固定参数生成；继承 ALS 的轴问题。见 [候选及融合](../../src/ranking/candidates.py#L167-L238)。历史采样行缺完整训练候选，部分原分数/名次无法独立复原，**UNKNOWN**。 | 在候选过滤后、监督标签合并前生成完整源列表与融合证据，记录请求时间、数据快照和配置；以完整并集重建融合列。 |
| 34 个特征 | **PASS**（原滚动调用链）：17 个用户/电影/对统计只聚合 `< C` 历史，另 17 个源和融合列来自同窗列表；候选没有就不凭空补分。**FAIL**（旧全量 Train 推断及通用 API 没有独立的严格门禁）；逐值保存血缘部分 **UNKNOWN**。见 [`FeatureContext`](../../src/ranking/features.py#L40-L83)、[构建](../../src/ranking/features.py#L175-L250) 和 [Batch 7.0 特征表](batch7_0_ranking_temporal_audit.md#5-全部-34-个特征的数据血缘)。 | 校验 34 列名称/顺序/类型、共享 C、输入行最大时间与候选血缘；未来变动不得影响固定 cutoff 的特征（未来窗标签只能影响成熟后的后续模型）。保留现有特征公式和缺失语义，不静默靠旧 ranker 填列通过。 |
| 保存特征文件与排序器二进制 | **UNKNOWN**：旧文件与模型元数据没有将快照、成熟窗口、训练样本、配置、代码和二进制用不可变标识联结；旧合并模型用于早窗是 **FAIL**。[保存契约](../../src/ranking/base.py#L101-L126)、[Batch 5 训练入口](../../scripts/run_batch5_ranking.py#L156-L228)。 | 旧文件只作样本数量核查；从已验证的 Train 重建，首次新产物强制 manifest/hash 和 cutoff 验证，禁止仅凭版本号加载。 |

### UNKNOWN 清单及阻塞范围

| 未知 | 当前证据缺口 | 是否阻塞正式实验与解除条件 |
|---|---|---|
| U1：历史 CF/ALS 数值和采样前融合血缘 | 旧工件未保存完整训练候选、召回拟合输入指纹，详见 Batch 7.0 U1。 | **阻塞复用旧工件，不阻塞从时点 Train 重建的设计**；正式运行前通过局部轴、快照、候选和 34 列血缘门禁，不以旧分数填洞。 |
| U2：历史模型二进制来源、真实到达/发布时间 | 没有不可变 lineage，也没有当时的 ingest / fit / publish 证据（Batch 7.0 U2）。 | **阻塞旧二进制复用、阻塞运营时间 PIT 认证**。新拟合＋批准事件时间回放语义可绕开历史二进制和发布时间未知；不得声称验证运营时间。 |
| U3：历史人工筛选/调参 | 当前代码可证 Validation 不参与 `fit`，但不能从保存记录排除历史人工选择（Batch 7.0 U3）。 | 不阻塞固定、预先登记的描述性 Validation 对照；**阻塞“未经选择的最终泛化”声明**。锁定现有超参、阈值、分母和协议，不按新结果反复调参，不启用 Test。 |
| U4：真实时点目录和局部轴影响 | 无历史目录可用性清单；局部轴会否改变召回/样本量和正支持范围，未重建对照（Batch 7.0 U4）。 | **阻塞严格目录下复用全量 ID 轴；阻塞正式运行直至批准代理并核验实现**。采用 Train 前缀目录＋正支持集合则不需要猜测真实上架时间；若要求真实上架证据，继续 `BLOCKED`。 |
| U5：Validation 完整性协议与统计代表性 | 只读核查可证固定归档下的时间条件；真实评分/曝光或晚到覆盖不可知。本设计的完整正反馈请求很少，且覆盖过滤会选择部分用户。 | **阻塞正式运行，待人工接受事件时间归档假设、保守充分条件和描述性结论范围**，或明确批准另外的归档观测合同并重新记账。不能只看最新日期推定全人群可评估。 |
| U6：真实冷启动请求名单 | 本项目没有截至 C 的独立请求/注册日志证据。 | **只阻塞冷启动扩展**。主名单按时点 Train 前缀，不能用 Validation 正反馈用户补冷启动。 |
| U7：重建样本与候选结果 | 正式样本量/模型是否拟合成功、完整正反馈的候选命中数量均未运行；W01 无源窗已确定。 | 不阻塞方案设计；**正式对照接收前必须实测、记录并检查**。两类不齐按规则标不可用；候选未命中是正常零值，不是拒绝运行理由。 |

## 7. 计划产物和追溯契约（未创建）

```text
reports/experiments/batch7_1/<run_id>/
    window_01/ … window_08/
        training_manifest.json
        training_summary.json
        model_metadata.json
        evaluation_metrics.json
    aggregate/
        window_comparison.csv
        request_accounting.csv
        experiment_summary.json
artifacts/ranking/batch7_1/<run_id>/window_XX/
    verified_snapshots_and_models/  # 如需持久化；仅本地、按现有忽略规则
```

- `training_manifest.json`：`window_id`、`request_cutoff`、`label_maturity_cutoff=C_k`、`validation_label_interval=[C_k,E_k)`、时区/端点语义、输入 allowlist、Train 内容哈希、候选/快照/训练行顺序哈希、每个来源窗 `C_i,E_i,mature_time_i` 及过滤原因。记录 `feature_schema_version`（顺序及公式版本）、`recall_artifact_version`（四源/融合参数及快照 ID）、`id_mapping_version`（规范有序 ID、scope 与哈希）、`code_commit_hash`、配置哈希、库版本和种子；未经记录的 dirty worktree 不作正式复现基准。
- `training_summary.json`：`train_sample_count,positive_count,negative_count,positive_ratio`、逐源窗分项与样本键规则；与旧工件计数差异如实记录，不视为改写历史指标。`model_metadata.json` 分模型记录 `model_type,model_parameters,random_seed`、训练 manifest/模型哈希、`fit_completed_at_utc` 与模拟 as-of、计数、状态及原因；W01 仍写元数据而不写假模型。
- `evaluation_metrics.json`：同窗三方案、单独 Popular/Router 诊断、K、标签区间、候选/请求对照指纹、覆盖分母、各项指标与计数/状态。`request_accounting.csv` 用窗口与方案的汇总计数区分用户/请求/条目；如保留内部逐请求回查记录，放本地忽略目录，不在公开汇总导出原始 ID、交互明细、标签或模型。`experiment_summary.json` 与 `window_comparison.csv` 区分全八窗和配对可用子集，保留 `null`、不可用窗口和原因。
- `<run_id>` 唯一，禁止覆盖 Batch 1–7.0 或先前 7.1 运行。分开标识分割文件版本与窗口派生快照；预先签核输入以 Train 和必要配置为训练侧唯一评分数据，Validation 只由评估侧读取。禁止读取 Test、完整评分表、旧全量 ID 映射或通过旧 loader 隐式拉入全量矩阵/缓存；预测冻结后才允许评估侧打开 Validation。

## 8. Batch 7.1-B 实施步骤（未执行）

1. 人工批准第 4、6 节的观测合同、时点目录及结果解释范围；冻结配置和口径。只读预检允许文件、窗口秒值和归档完整性证据，确认不存在必须借 Test 解决的缺口。
2. 在独立入口/适配层从 Train 前缀重建窗口局部轴、矩阵、四源、候选和特征；从各来源窗原 Train 标签期重建训练样本并冻结血缘。先验证同秒上界、跨用户未来事件、未来目录变化、全量工件拒绝、截尾不能提前成熟、重复键及排序公平性；不更改已有算法。
3. 按成熟时间为每个 C 选行和训练两个独立 ranker；记录输入一致性和不可用原因。缓存必须以完整快照和候选标识隔离；预检不满足时停止，不退回旧模型。
4. 冻结各方案输出后再连接 Validation，检查改变 Validation 标签不改变预测；验证无正/候选无正/不完整/不可用的组合和 `null` 与 0 语义。确认完整请求统计可重算、Test 文件从未读、W01 未 fit。若正式运行获准，使用新目录输出全八窗与配对子集，结论限于预登记总体。

## 9. Batch 7.1-B 准入检查表

| # | 检查 | 状态 |
|---:|---|---|
| 1 | 八窗 cutoff、历史、标签观察起止已确定 | **PASS**，现有两批工件与 Train 对账 |
| 2 | 标签成熟以完整观察终点、而非编号或起点为准 | **PASS（规则）** |
| 3 | UTC 整秒、90×86400、等号和端点规则 | **PASS（规则）** |
| 4 | 每窗允许的训练范围、W01 无成熟样本及其余窗口的历史计数 | **PASS（范围核查）**；重建后实际可用性仍 UNKNOWN |
| 5 | Validation 请求名单、观察证明、分母和不可评账目 | **规则已给，待签核**；只读核查完整率 1.14% |
| 6 | W01 排序不可用、保留召回/路由 | **PASS（规则）** |
| 7 | RRF / LR / LightGBM 同请求和同排前候选的协议 | **PASS（规则）** |
| 8 | Train/Validation/Test 隔离与留档要求 | **PASS（设计）**；7.1-B 执行门禁尚未实现 |
| 9 | 特征、ID 映射和其他 UNKNOWN 已列并分级 | **PASS**，见第 6 节 |
| 10 | 阻塞项有处理方案且已获准 | **BLOCKED**：需批准事件时间回放而非运营时间认证、Train 前缀目录代理/支持过滤，以及低覆盖的保守 Validation 主协议；正式运行还需先核验重建和门禁。 |

**准入结论：`BLOCKED`。** 设计问题已有明确建议，但未替维护者批准观测语义或放宽证据。审阅可逐项确认：①事件时间归档回放；②Train 前缀目录＋正支持白名单；③保守完整性、171 个有正反馈请求的描述性总体及不做冷启动扩展。不批准其中任一项时应先修订协议，不能转入正式实施。

执行记录：现有 Git 工作区 `算法/MovieLens-Recommender` 已核对为 MovieLens 项目。在其中只做代码/报告检查、限定列的 Train/Validation 和训练样本只读统计、文档校验；唯一变更为本设计文档。不读取 Test 或模型二进制，不训练、不运行正式评估或 pytest，不更改已有代码/配置/数据/产物，不操作 RepoPilot；本批未提交或推送。到此停止，等待人工审阅。
