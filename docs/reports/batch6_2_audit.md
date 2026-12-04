# Batch 6.2.0 用户状态与冷启动能力审计报告

- **审计日期**：2026-12-04
- **项目目录**：`算法/suanfa`
- **审计性质**：只读审计。除本报告外，未修改业务代码、配置、数据、测试或实验产物。
- **当前测试基线**：`504 passed in 19.47s`（Batch 1–5 + Batch 6.1）
- **数据边界**：用户状态、电影热度、Popular 排序与所有分布统计只使用 **Train**；
  Validation 只作为离线评估标签，Test 全程未加载。
- **Git 状态**：`算法/suanfa` 当前**不是 Git 仓库**（`fatal: not a git repository`）。
  因此本报告不能提供 `git diff` 级别的变更证明，只能声明“除本报告外未写入其他文件”。
  RepoPilot 目录未被读取或修改。

> 本报告只回答 Batch 6.2.0 的数据分布与冷启动能力问题。Batch 6.2.1–6.2.4 尚未开始。

---

## 1. 审计范围与方法

### 1.1 已阅读的代码

```text
src/strategy/sources.py        RecallSource
src/strategy/context.py        RecommendationContext
src/strategy/result.py         RecommendationItem / RecommendationResult
src/strategy/trace.py          StageTrace / TraceStatus
src/strategy/config.py         StrategyConfig
src/strategy/base.py           BaseRecommendationStrategy
src/recall/base.py             BaseRecommender 的未知用户/无历史短路
src/recall/popular.py          PopularRecommender 与 top_items()
src/recall/item_cf.py          ItemCFRecommender
src/recall/user_cf.py          UserCFRecommender
src/recall/als.py             ALSRecommender
src/recall/data.py             RecallDataset（Train-only 数据边界）
src/recall/candidate.py        rank_candidates 过滤/排序/截断
src/recall/service.py          RecallService
src/evaluation/recall_evaluator.py  Validation 离线评估
src/ranking/feature_schema.py  34 个排序特征（含 user_activity_level）
src/ranking/service.py         RankingService
configs/config.yaml            基础配置
configs/ranking.yaml           Batch 5 配置（user_activity_edges: [10, 50]）
```

### 1.2 已读取的数据产物

```text
data/split/train.parquet                  797,758 行
data/split/train_positive.parquet         469,250 行
data/split/validation.parquet              99,692 行（仅评估用）
data/split/validation_positive.parquet     53,006 行（仅评估用）
data/split/user_history.parquet           797,758 行（全部为 Train）
data/split/train_interaction_matrix.npz   (6040, 3706)
data/split/train_positive_matrix.npz      (6040, 3706)
data/processed/movies.parquet              3,883 行
data/processed/users.parquet               6,040 行
data/split/split_metadata.json
```

### 1.3 三个必须区分的口径

| 口径 | 定义 | 本报告用途 |
|---|---|---|
| **总交互数** | 用户在 **Train** 中的所有评分记录数（rating 1–5） | 用户活跃度、`low_activity_max_history` |
| **正反馈数** | 用户在 **Train** 中 rating >= 4 的记录数 | 协同过滤可用性、`min_positive_history` |
| **当前请求可用历史数** | 以某个全局 Train 时间截断点 `cutoff` 为请求时点，用户满足 `timestamp < cutoff` 的 Train 记录数 | 模拟“当前请求时点”的状态变化 |

三者不混用。原始数据 1,000,209 条，其中 Train 797,758、Validation 99,692、Test 102,759；
**本报告的所有分布、阈值和 Popular 排序只来自 Train**。Validation Positive 只用于
第 6 节的 Popular 基线评估，不参与任何阈值或热度确定。

---

## 2. 用户历史分布（阶段 0.1）

### 2.1 总体计数

| 指标 | 数值 |
|---|---:|
| 用户总数 | 6,040 |
| 有 Train 交互的用户数 | 6,040（100%） |
| 无 Train 交互的用户数 | 0（0%） |
| 有 Train 正反馈的用户数 | 6,038（99.967%） |
| 有 Train 交互但无正反馈的用户数 | 2（0.033%） |
| Train 交互总数 | 797,758 |
| Train 正反馈总数 | 469,250 |

**关键事实**：在现有 Batch 2 切分下，每个用户都至少有 16 条 Train 交互（因为
`min_user_interactions=20`，Train 占 80%）。因此**离线切分中不存在真正的“零历史新用户”**。
冷启动只能通过“隔离历史”的模拟实验构造，不能声称是真实新用户效果。

有 Train 交互但无正反馈的 2 个用户：

| user_id | Train 总交互 | Train 正反馈 |
|---|---:|---:|
| 3598 | 52 | 0 |
| 4486 | 40 | 0 |

这两名用户虽然“有历史”，但 ItemCF / UserCF / ALS 都会返回 `no_positive_history`
（`src/recall/item_cf.py:79`、`src/recall/user_cf.py:95`、`src/recall/als.py:200`），
因此不能简单归为 `normal_activity`。

### 2.2 每用户分布

| 统计量 | 总交互数 | 正反馈数 | 请求时点可用历史数（最终 cutoff） |
|---|---:|---:|---:|
| min | 16 | 0 | 16 |
| P25 | 35 | 22 | 35 |
| P50 | 76 | 47 | 76 |
| P75 | 166 | 100 | 166 |
| P90 | 320 | 181 | 320 |
| P95 | 444 | 249 | 444 |
| max | 1,851 | 1,206 | 1,851 |
| mean | 132.08 | 77.69 | 132.08 |
| std | 154.20 | 86.91 | 154.20 |

说明：最终 cutoff 取 Train 最大时间戳时，“可用历史数”等于 Train 总交互数。
更早请求时点的前缀分布在 2.4 节给出。

### 2.3 历史长度区间分布

**总交互数（Train）**

| 区间 | 用户数 | 占比 |
|---|---:|---:|
| 0 | 0 | 0.00% |
| 1–4 | 0 | 0.00% |
| 5–9 | 0 | 0.00% |
| 10–19 | 416 | 6.89% |
| 20–49 | 1,789 | 29.62% |
| 50–99 | 1,382 | 22.88% |
| 100–199 | 1,228 | 20.33% |
| 200–499 | 991 | 16.41% |
| 500+ | 234 | 3.87% |

**正反馈数（Train）**

| 区间 | 用户数 | 占比 |
|---|---:|---:|
| 0 | 2 | 0.03% |
| 1–4 | 15 | 0.25% |
| 5–9 | 183 | 3.03% |
| 10–19 | 1,114 | 18.44% |
| 20–49 | 1,829 | 30.28% |
| 50–99 | 1,377 | 22.80% |
| 100–199 | 1,026 | 16.99% |
| 200–499 | 469 | 7.76% |
| 500+ | 25 | 0.41% |

### 2.4 不同请求时点的状态变化（只用 Train 时间戳）

以全局 Train 时间分位数为请求 cutoff，仅统计 `timestamp < cutoff` 的 Train 交互：

| 全局 cutoff | 时间 | cold_start | low_activity | normal_activity |
|---|---|---:|---:|---:|
| P10 | 2000-06-08 | 5,366（88.84%） | 65（1.08%） | 609（10.08%） |
| P25 | 2000-08-02 | 4,352（72.05%） | 179（2.96%） | 1,509（24.99%） |
| P50 | 2000-10-19 | 2,901（48.03%） | 319（5.28%） | 2,820（46.69%） |
| P75 | 2000-11-23 | 1,085（17.96%） | 570（9.44%） | 4,385（72.60%） |
| P90 | 2000-12-13 | 260（4.30%） | 612（10.13%） | 5,168（85.56%） |
| P100 | 2003-02-24 | 0（0.00%） | 555（9.19%） | 5,485（90.81%） |

该表证明：**同一用户在不同时间点可能属于不同状态**。例如 user 279（Train 37 条、
正反馈 14 条）在 P10–P75 为 `cold_start`，P90 为 `low_activity`，P100 为
`normal_activity`。因此状态阈值必须配置化，且分类器只能使用“请求时点之前”的计数，
不能把最终 Train 计数当成所有请求时点的状态。

---

## 3. 用户状态阈值（阶段 0.2）

### 3.1 建议的状态定义

```text
cold_start       : user_history_count == 0
low_activity     : 1 <= user_history_count <= low_activity_max_history
                   或 user_positive_history_count < min_positive_history
normal_activity  : user_history_count > low_activity_max_history
                   且 user_positive_history_count >= min_positive_history
```

建议配置：

```yaml
user_state:
  cold_start_max_history: 0
  low_activity_max_history: 20
  min_positive_history: 1
```

边界行为：

| 输入 | 状态 |
|---|---|
| history=0, positive=0 | `cold_start` |
| history=1, positive=0 | `low_activity`（正反馈不足） |
| history=1, positive=1 | `low_activity` |
| history=20, positive=1 | `low_activity` |
| history=21, positive=0 | `low_activity`（正反馈不足） |
| history=21, positive=1 | `normal_activity` |
| history=52, positive=0（user 3598） | `low_activity` |
| 负数 history 或 positive | 拒绝（`ValueError`） |
| positive > history | 拒绝（`ValueError`） |

三个状态**连续、无重叠**：cold 只覆盖 0；low 覆盖 1–20 以及“有历史但无正反馈”；
normal 覆盖 >20 且至少有 1 条正反馈。

### 3.2 阈值的数据依据

- **`low_activity_max_history = 20`**
  - Train 每用户总交互 P10 = 21，P5 = 18，min = 16。20 是 P10 附近最接近的整数边界。
  - Train 总交互 <= 20 的用户为 553 人（9.16%），属于底部约十分之一。
  - 若沿用示例值 10，则 Train 中 **0 人** 满足（min=16），阈值没有区分度；
    若取 50，则 2,227 人（36.87%）被归为低活跃，范围过宽，不利于“低活跃降级”的
    精确表达。综合分位数与业务可解释性，选择 20。
  - 20 也与 Batch 2 的 `split.min_user_interactions = 20` 对齐：低于该值的用户在
    原始切分中本就不被接受，因此 20 是“最低可用历史”的自然边界。
- **`min_positive_history = 1`**
  - 2 名用户有 Train 历史但 0 条正反馈；ItemCF/UserCF/ALS 均返回
    `no_positive_history`。若把他们归为 `normal_activity`，会与协同过滤的实际可用性
    矛盾，因此必须归为 `low_activity`。
  - 正反馈数 >= 1 是协同过滤能产生候选的最低条件，不引入额外业务假设。
- **`cold_start_max_history = 0`**
  - 与任务定义一致：没有可用历史交互即冷启动。
  - 离线切分中 0 人命中；真实新用户场景命中。模拟实验必须显式隔离历史。

### 3.3 最终状态分布（以 Train 最终 cutoff 为请求时点）

| 状态 | 用户数 | 占比 |
|---|---:|---:|
| cold_start | 0 | 0.00% |
| low_activity | 555 | 9.19% |
| normal_activity | 5,485 | 90.81% |
| 合计 | 6,040 | 100.00% |

其中 low_activity = 553 人（history <= 20）+ 2 人（history > 20 但 positive = 0）。

### 3.4 分类器边界要求

1. 输入只使用请求时点之前可用的计数；分类器本身不访问数据库、不读文件、不查
   Validation/Test。
2. 无历史用户必须识别为 `COLD_START`。
3. 历史数达到阈值边界时行为明确（20 → low，21 → normal，前提 positive >= 1）。
4. 拒绝负数；拒绝 `positive > history`；拒绝 bool 伪装成 int。
5. 阈值从 `StrategyConfig` 或专门配置对象传入，不写死在分类器内部。
6. 分类结果写入 `RecommendationContext.user_activity_level`（Batch 6.1 已有该字段）。
7. 分类器只做状态判断，不承担召回、排序或推荐。

---

## 4. 电影冷启动分布（阶段 0.3）

### 4.1 总体计数

| 指标 | 数值 |
|---|---:|
| 电影目录总数 | 3,883 |
| Train 中有交互记录的电影数 | 3,667 |
| Train 中有正反馈记录的电影数 | 3,465 |
| 目录中存在但 Train 无交互（Catalog-only） | 216 |
| Train 有交互但无正反馈（Interaction-only-negative） | 202 |
| 低支持（正反馈 1–9 条） | 845 |
| 足够支持（正反馈 >= 10 条） | 2,620 |

其中：

- 216 部 Catalog-only 电影里，177 部在**全量数据**中也没有评分，39 部只有
  Validation/Test 评分（即不在 Train 中出现）。这 216 部都不在
  `movie_id_mapping` 中（映射只包含至少有一条评分的 3,706 部电影）。
- 202 部 Interaction-only-negative 电影**有 Train 交互**，只是 rating 都 < 4；
  它们与“完全没有交互”的 Catalog-only 必须分开。
- 845 + 2,620 = 3,465，正好等于 Train 正反馈电影数。

### 4.2 交互次数与正反馈次数分布

| 统计量 | Train 交互次数 | Train 正反馈次数 |
|---|---:|---:|
| min | 0 | 0 |
| P25 | 18 | 5 |
| P50 | 80 | 28 |
| P75 | 253.5 | 123.5 |
| P90 | 572.8 | 342 |
| P95 | 848.8 | 548.7 |
| P99 | 1,524.08 | 1,192.44 |
| max | 3,149 | 2,627 |

**Train 交互次数区间**

| 区间 | 电影数 | 占比 |
|---|---:|---:|
| 0 | 216 | 5.56% |
| 1 | 137 | 3.53% |
| 2–4 | 193 | 4.97% |
| 5–9 | 185 | 4.76% |
| 10–19 | 276 | 7.11% |
| 20–49 | 592 | 15.25% |
| 50–99 | 509 | 13.11% |
| 100–499 | 1,300 | 33.48% |
| 500+ | 475 | 12.23% |

**Train 正反馈次数区间**

| 区间 | 电影数 | 占比 |
|---|---:|---:|
| 0 | 418 | 10.76% |
| 1 | 160 | 4.12% |
| 2–4 | 316 | 8.14% |
| 5–9 | 369 | 9.50% |
| 10–19 | 441 | 11.36% |
| 20–49 | 603 | 15.53% |
| 50–99 | 459 | 11.82% |
| 100–499 | 887 | 22.84% |
| 500+ | 230 | 5.92% |

### 4.3 建议的电影状态定义

```text
CATALOG_ONLY              : train_interactions == 0
INTERACTION_ONLY_NEGATIVE : train_interactions > 0 且 train_positive == 0
LOW_SUPPORT               : 0 < train_positive < low_support_min_positive_interactions
SUPPORTED                 : train_positive >= low_support_min_positive_interactions
```

建议配置：

```yaml
item_state:
  low_support_min_positive_interactions: 10
```

选择 10 的依据：

- 电影正反馈次数 P25 = 5，P50 = 28；阈值 10 把正反馈最少的约 17.5% 电影划为
  low-support，仍保留 2,620 部（67.47%）Supported。
- 与 Batch 2 已有的 `long_tail_movies_le_10_train = 542` 以及 Batch 4/5 用户分层
  `segment_edges = [10, 50]` 的“10”边界一致，便于跨批次解释。
- 其他候选阈值的敏感性：

| 阈值 | LOW_SUPPORT | SUPPORTED |
|---:|---:|---:|
| 1 | 0 | 3,465 |
| 2 | 160 | 3,305 |
| 5 | 476 | 2,989 |
| **10** | **845** | **2,620** |
| 20 | 1,286 | 2,179 |
| 50 | 1,889 | 1,576 |

> 10 是设计选择，不是唯一正确答案。6.2.3 实现时必须把该阈值配置化，并在报告中
> 明确其对低支持电影召回/覆盖的影响。

### 4.4 电影状态分布（阈值 10）

| 状态 | 电影数 | 占比 |
|---|---:|---:|
| CATALOG_ONLY | 216 | 5.56% |
| INTERACTION_ONLY_NEGATIVE | 202 | 5.20% |
| LOW_SUPPORT | 845 | 21.76% |
| SUPPORTED | 2,620 | 67.47% |
| 合计 | 3,883 | 100.00% |

### 4.5 元数据完整率与内容侧冷启动可行性

| 字段 | 完整率 | 说明 |
|---|---:|---|
| title | 100.00% | 3,883/3,883 非空 |
| year | 100.00% | 3,883/3,883 非空，范围 1919–2000 |
| genres | 100.00% | 3,883/3,883 非空 |
| genres_list | 100.00% | 3,883/3,883 至少 1 个类型 |
| title 中的 `(YYYY)` | 100.00% | 3,883/3,883 可解析 |

- 类型词表共 18 个（与 `configs/config.yaml` 一致）；每部电影平均 1.65 个类型，
  分布为：1 个类型 2,025 部、2 个 1,322 部、3 个 421 部、4 个 100 部、
  5 个 14 部、6 个 1 部。
- 216 部 Catalog-only 电影的 title/year/genres **全部完整**；202 部
  Interaction-only-negative 电影同样有完整元数据。
- **结论**：元数据层面具备内容侧冷启动的最低可行性（类型 + 年份 + 标题），
  但当前没有内容模型、没有用户内容画像，也没有跨模态/剧情文本。本阶段只报告
  完整率，不训练内容模型、不生成伪造内容相似度。
- **后续建议**（不属于 Batch 6.2.0）：可先做基于 Genre/Year 的规则型内容相似度，
  或 TF-IDF（genres + title_clean）作为低支持电影的候选补充；必须与协同过滤
  分开报告，不能把内容规则结果说成协同个性化。

---

## 5. 现有 Popular 实现审计（阶段 0.4）

### 5.1 BaseRecommender 的未知用户短路

`src/recall/base.py` 的 `recommend_with_details()` 在进入算法实现之前做了两次短路：

```text
src/recall/base.py:124-126
    user_index = self.dataset.user_index(normalized_user_id)
    if user_index is None:
        return self._outcome(started, "unknown_user")

src/recall/base.py:127-128
    if self.dataset.interaction_count(user_index) == 0:
        return self._outcome(started, "no_train_history")
```

因此：

- 未知用户永远不会进入 `_recommend_index()`；
- 有映射但 Train 交互为 0 的用户也不会进入；
- `PopularRecommender` 继承 `BaseRecommender`，同样受此短路影响；
- **不能通过 `PopularRecommender.recommend()` 给无历史用户做兜底**。

只读验证：

```text
popular.recommend_with_details(999999)
-> recommendations=(), candidate_count=0, neighbor_count=0, reason="unknown_user"
```

### 5.2 PopularRecommender 的实际调用过程

```text
PopularRecommender.__init__
  -> dataset.positive_counts                    # train_positive_matrix 的列 bincount
  -> supported = positive_users >= min_positive_users
  -> order = lexsort((movie_id, -positive_users))
  -> _ranked_indices / _supported_mask

PopularRecommender._recommend_index
  -> dataset.seen_movie_indices(user_index)     # 已看过滤
  -> eligible = _ranked_indices[~seen]
  -> 取前 top_k，score = positive_users
```

训练数据来源：

- `RecallDataset.load()` 只加载 Batch 2 的 **Train** 产物；
- `positive_counts` 来自 `train_positive_matrix.npz`；
- `user_history.parquet` 中 `split` 全部为 `train`；
- Validation/Test 不进入 Popular 统计。

### 5.3 Popular 能否在不依赖用户历史的情况下产生全局热门列表？

**能，但只能通过 `top_items()`，不能通过 `recommend()`。**

`src/recall/popular.py:58-66`：

```python
def top_items(self, top_k: int = 10) -> list[tuple[int, float]]:
    """Return global marketing-style Top-N items under Train-only stats."""
    if not 1 <= top_k <= self.max_top_k:
        raise ValueError(...)
    selected = self._ranked_indices[:top_k]
    return [
        (int(self.dataset.movie_ids[index]), float(self.positive_users[index]))
        for index in selected
    ]
```

只读验证的全局 Top-10（Train 正反馈唯一用户数）：

```text
(2858, 2627), (260, 2384), (1196, 2303), (2028, 2064), (1198, 2055),
(593, 2003), (1210, 1960), (2571, 1959), (589, 1872), (527, 1852)
```

`top_items()` 的特点：

- 不需要用户历史，适合冷启动兜底；
- 只返回 `positive_users >= min_positive_users` 的 Supported 电影；
- 不处理已看过滤，调用方必须自己做；
- 受 `max_top_k=100` 限制；
- 返回的 score 是真实 Train 正反馈唯一用户数，不是伪造的个性化分数。

### 5.4 目录约束验证

- `movie_id_mapping` 大小 3,706，全部是目录内电影（`mapping_ids - catalog_ids = 0`）；
- 目录 3,883 部，其中 177 部没有任何评分，不在映射中；
- Popular 的 `_ranked_indices` 只包含映射内的 3,465 部 Supported 电影；
- 因此 Popular 天然不会推荐目录外电影，但会**排除** 216 部 Catalog-only 和
  202 部 Interaction-only-negative 电影。这是事实约束，不是缺陷；兜底结果必须
  如实报告覆盖缺口。

### 5.5 Popular 基线（只读评估，作为兜底上限参考）

使用现有 `PopularRecommender` + `RecallEvaluator`，在 Validation Positive 上评估
（5,789 名可评估用户；Validation 只作为标签，不参与 Popular 排序）：

| 指标 | @10 | @20 |
|---|---:|---:|
| Recall | 0.049250 | 0.094169 |
| Precision | 0.044671 | 0.039696 |
| NDCG | 0.058471 | 0.070677 |
| HitRate | 0.258939 | 0.388323 |
| Coverage | 0.035786 | 0.053680 |

评估口径：

- 可评估用户 5,789；排除 251 名无映射内 Validation 正反馈的用户；
- 总 Validation 正反馈 53,006 条；未映射相关记录 0 条；
- 落在“无 Train 正反馈电影”上的相关记录 30 条（这些电影任何基于 Train 正反馈的
  召回都无法命中，是召回上限的客观约束）；
- Coverage 分母为 `train_positive_items = 3,465`；
- 该结果与 Batch 5 README 的 Popular 行一致（R@10=0.0493、R@20=0.0942、
  NDCG@10=0.0585、HR@10=0.2589、C@10=0.0358），说明评估口径未漂移。

**这不是个性化推荐效果，只是全局 Popular 兜底的上限参考。**

---

## 6. 冷启动兜底的最小改动方案（设计，不实施）

### 6.1 核心原则

1. **不修改 `BaseRecommender.recommend_with_details()` 的默认短路行为。**
2. 新增独立的 `PopularFallbackStrategy` 适配器，组合（而不是继承改造）
   `PopularRecommender`。
3. 冷启动用户不调用 ItemCF/UserCF/ALS；不伪造个性化分数。
4. 兜底结果记录真实来源 `RecallSource.POPULAR`、真实 Popular 分数、真实过滤统计。
5. `fallback_used=True`，`fallback_reason` 明确写“用户无可用历史导致 Popular 兜底”。

### 6.2 建议接口

```text
src/strategy/cold_start.py

class PopularFallbackStrategy(BaseRecommendationStrategy):
    strategy_name = "popular_fallback"

    def __init__(
        self,
        popular: PopularRecommender,
        *,
        catalog_movie_ids: Collection[int] | None = None,
    ) -> None: ...

    def recommend(self, context: RecommendationContext) -> RecommendationResult: ...
```

实现要点：

- 通过 `popular.top_items(over_fetch)` 取全局排序；`over_fetch` 至少为
  `request_top_k + len(seen)`，或直接取 `min(supported_item_count, max_top_k)`；
- 用 `context.user_id` 对应的 Train 已看集合过滤（冷启动用户已看集合为空）；
- 过滤目录外 movie_id（防御性检查；当前 Popular 不会产生）；
- 截断到 `context.request_top_k`；
- 每个 `RecommendationItem`：
  - `recall_contributions=(RecallContribution(source=RecallSource.POPULAR, rank=..., score=positive_users),)`
  - `ranking_score=None`（没有排序模型）
  - `reranking_score=None`
  - `metadata={"score_source": "train_positive_users", "positive_users": ...}`
- `RecommendationResult`：
  - `strategy_name="popular_fallback"`
  - `recall_sources=(RecallSource.POPULAR,)`
  - `fallback_used=True`
  - `fallback_reason="cold_start_no_available_history: popular_fallback"`
  - `model_versions={}`（Popular 没有训练模型版本，不能伪造 `v1`）
  - `execution_trace` 至少记录 `user_state`、`popular_ranking`、`filtering`、
    `truncation` 四个 stage 的真实状态；
  - `request_top_k=context.request_top_k`。

### 6.3 低活跃用户的基础降级

低活跃用户（1 <= history <= 20 或 positive = 0）按以下顺序：

1. 若 positive > 0，尝试可用的协同过滤推荐（ItemCF / UserCF / ALS）；
2. 若候选为空、推荐器不可用或返回 `no_positive_history` / `no_candidates`，
   使用 Popular fallback；
3. 记录 `fallback_reason`（例如 `low_activity_no_candidates: popular_fallback`）；
4. 不把 Popular 结果标记为个性化结果；不声称低活跃用户已获得可靠个性化推荐；
5. 若协同过滤正常返回，保留真实来源与真实分数，`fallback_used=False`。

本阶段不要求完成完整多路召回、融合和排序；只做“可用则用、不可用则兜底”的安全降级。

### 6.4 接口限制（必须在 6.2.2 前确认）

| 限制 | 说明 | 建议 |
|---|---|---|
| `top_items()` 上限 100 | `max_top_k=100`，`request_top_k` 若 >100 会报错 | 策略层校验 `request_top_k <= 100`，或新增无上限的 `global_ranking()` |
| `top_items()` 不含已看过滤 | 调用方必须过滤 | 适配器负责过滤并记录 `filtering_statistics` |
| Popular 只覆盖 Supported 电影 | 216 Catalog-only + 202 Negative-only 不在候选 | 如实报告覆盖缺口，不伪造 |
| `RecommendationResult` 空结果约束 | 空列表必须保留 `fallback_reason` 或 `execution_trace` | 兜底为空时写 `fallback_reason` |
| `StrategyConfig` 无 `max_top_k` | 当前只有 `default_top_k` | 6.2.2 可新增 `max_top_k` 或复用 `PopularRecommender.max_top_k` |
| `RecommendationContext.user_activity_level` 是自由文本 | 没有枚举约束 | 6.2.1 用 `UserState.value` 写入，测试断言 |

### 6.5 明确不做的事

- 不修改 `BaseRecommender` 默认行为；
- 不复制一套不同口径的 Popular 算法；
- 不用 Validation/Test 计算热度；
- 不把 Popular 兜底说成个性化推荐；
- 不为了构造冷启动样本修改原始数据；
- 不在本阶段实现完整多路召回、融合、排序、MMR、Agent/LLM/API/前端。

---

## 7. 冷启动能力结论与风险

### 7.1 结论

1. **用户侧**：离线切分中 0 名 cold_start 用户；所有用户都有至少 16 条 Train 交互。
   真实新用户冷启动只能通过隔离历史模拟，不能把现有 Validation 指标当作新用户效果。
2. **低活跃侧**：按建议阈值 20，low_activity 555 人（9.19%）；其中 2 人有历史但
   无正反馈，协同过滤不可用，必须走 Popular 兜底。
3. **电影侧**：Catalog-only 216 部（5.56%）、Interaction-only-negative 202 部
   （5.20%）、Low-support 845 部（21.76%）、Supported 2,620 部（67.47%）。
   四类必须分开，不能把“无正反馈”说成“无交互”。
4. **Popular 兜底**：现有 `PopularRecommender.top_items()` 已经可以在不依赖用户历史
   的情况下产生 Train-only 全局热门列表；`recommend()` 因 `BaseRecommender` 短路
   不能直接用于未知/无历史用户。最小改动是新增独立适配器，不修改基类。
5. **内容侧**：title/year/genres 完整率 100%，具备最低可行性；但当前没有内容模型，
   本阶段不训练、不伪造内容相似度。
6. **Popular 基线**：R@10=0.0493、R@20=0.0942、NDCG@10=0.0585、
   HR@10=0.2589、Coverage@10=0.0358（5,789 名可评估用户），与 Batch 5 一致。

### 7.2 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| 无真实新用户 | 不能报告真实冷启动 Recall | 明确标注模拟实验；只用请求时点前历史 |
| Popular 覆盖缺口 | 216+202 部电影无法被兜底命中 | 报告覆盖缺口；后续内容侧补充 |
| 重活跃用户已看过滤 | 低活跃用户可能候选不足 | `top_items` 过取 + 已看过滤 + 空结果 reason |
| Popular 被误解为个性化 | 指标解释错误 | `fallback_used=True`、`strategy_name=popular_fallback`、报告中明确 |
| 阈值选择 | 20/10 是设计选择，不是唯一答案 | 配置化；报告敏感性表；后续可实验 |
| 候选池上限 | Population 基线 R@20 仅 0.094 | 不夸大；策略报告同时给候选池与 Top-K |
| 无 Git 仓库 | 无法提供 `git diff` | 明确声明；用文件清单和测试基线证明 |

---

## 8. 测试与质量基线

| 检查项 | 结果 |
|---|---|
| Batch 1–5 原有测试 | 370 passed（历史基线） |
| Batch 6.1 新增测试 | 134 passed（历史基线） |
| 当前完整 pytest | **504 passed in 19.47s** |
| 失败/跳过 | 0 failed / 0 skipped |
| 代码修改 | 除本报告外无 |
| RepoPilot | 未读取、未修改 |
| Git | `算法/suanfa` 不是 Git 仓库，无法 `git diff` |

本阶段未运行 Ruff / pip check，因为 Batch 6.2.0 是只读审计，未新增源码。Ruff 与
依赖检查应在 6.2.4 完成全部实现后执行。

---

## 9. 下一阶段实施清单（未执行）

### 6.2.1 用户状态识别

```text
新增 src/strategy/user_state.py
  UserState(StrEnum): COLD_START / LOW_ACTIVITY / NORMAL_ACTIVITY
  UserStateConfig: cold_start_max_history=0, low_activity_max_history=20,
                   min_positive_history=1
  UserStateClassifier.classify(user_history_count, user_positive_history_count)
  UserStateClassifier.classify_many(...)
新增 tests/test_user_state.py
```

必须覆盖：无历史、只有负反馈、只有正反馈、低活跃、正常活跃、阈值 20/21 边界、
负数、positive > history、bool 输入、配置非法、不同时间点状态变化。

### 6.2.2 Popular 冷启动兜底

```text
新增 src/strategy/cold_start.py
  PopularFallbackStrategy(BaseRecommendationStrategy)
新增 tests/test_cold_start_strategy.py
```

必须覆盖：未知用户兜底、真实 Train Popular 来源、不调用 UserCF/ItemCF、
不伪造 ranking_score、去重、top_k、目录外过滤、Popular 为空、fallback 字段一致、
trace 真实、组件失败不静默吞错。

### 6.2.3 电影冷启动状态识别

```text
新增 src/strategy/item_state.py
  ItemState(StrEnum): CATALOG_ONLY / INTERACTION_ONLY_NEGATIVE / LOW_SUPPORT / SUPPORTED
  ItemStateConfig: low_support_min_positive_interactions=10
  ItemStateClassifier.from_dataset(dataset)  # 预计算，不在 classify 时扫描全量
  ItemStateClassifier.classify(movie_id)
  ItemStateClassifier.classify_many(movie_ids)
新增 tests/test_item_state.py
```

必须覆盖：Catalog-only、Interaction-only-negative、Low-support、Supported、
目录外电影报错、元数据缺失、批量识别、阈值边界。

### 6.2.4 测试、实验与报告

```text
docs/reports/batch6_2.md
```

至少包含：用户历史分布、阈值依据、状态数量/占比、电影状态数量/占比、
Popular 兜底实现、冷启动推荐样例、低活跃降级样例、元数据完整率、
内容侧可行性、测试结果、已知问题、下一阶段建议。

---

## 10. 验收结论

- 已完成用户历史分布、用户状态阈值、电影冷启动分布、Popular 实现审计。
- 已确认离线切分中没有真实冷启动用户，冷启动必须模拟。
- 已确认 `BaseRecommender` 的未知用户/无历史短路，Popular 必须通过独立适配器
  复用 `top_items()`，不能修改基类默认行为。
- 已确认电影元数据完整，但本阶段不训练内容模型。
- 当前完整测试 **504 passed**，无回退。
- 本阶段除本报告外未修改任何文件；`算法/suanfa` 不是 Git 仓库。
- **Batch 6.2.0 审计结束，等待验收。未开始 Batch 6.2.1。**
