# Batch 6.2.2 热门推荐兜底策略 完成报告

- **完成日期**：2026-12-05
- **项目目录**：`算法/MovieLens-Recommender`
- **阶段性质**：Batch 6.2.2 实现；未修改 Batch 1–5 召回/排序算法、Batch 6.1 数据契约、
  Batch 6.2.1 用户状态分类器、数据切分方式与 `BaseRecommender`。
- **数据边界**：热门度只来自 `RecallDataset` 的 Train 正反馈矩阵；不读取
  Validation/Test，不修改训练/热门度计算。
- **Git 状态**：本批次改动均位于 `MovieLens-Recommender` 仓库；未触碰
  `Software Engineering Agent` 下的 RepoPilot。

---

## 1. 本批次实现内容

1. 新增 `PopularFallbackStrategy`，实现 `BaseRecommendationStrategy.recommend`，
   返回统一 `RecommendationResult`。
2. 复用 `PopularRecommender.top_items()` 获取 Train-only 热门列表，不重新实现热门度。
3. 实现已看过滤、去重、无效电影 ID 过滤、输出截断（`min(config.top_k, request_top_k)`）。
4. 实现四类兜底原因：`cold_start_user`、`no_positive_history`、`empty_recall`、
   `recall_failure`。
5. 支持注入个性化召回上游 `BaseRecommendationStrategy`：
   - `LOW_ACTIVITY` 且有正反馈时优先保留上游结果；
   - 上游为空 → `empty_recall` 兜底；
   - 上游可恢复异常 → `recall_failure` 兜底；
   - `NORMAL_ACTIVITY` 原样保留上游结果，不被兜底覆盖。
6. 实现 `FallbackConfig` 与 `configs/strategy.yaml` 的 `fallback` 段，严格校验
   `enabled`、`strategy`、`top_k`、`exclude_seen`，缺失段落使用默认值。
7. 为每次执行写入 `StageTrace`，记录阶段状态、是否兜底、原因、输入池、输出数、
   召回来源、用户状态与模型版本。
8. 显式定义可恢复异常 `RecoverableRecallError`（以及 `TimeoutError`）；其他异常
   （配置错误、数据结构错误、程序缺陷）原样向上抛出，不被静默吞掉。
9. 提供 `direct_fallback_reason(context)` 作为后续状态路由的最小入口，未实现完整
   `RecommendationRouter`。
10. 新增 72 项专项测试；更新 `src/strategy/__init__.py` 导出。

---

## 2. 修改文件清单

| 文件 | 操作 | 说明 |
|---|---|---|
| `src/strategy/fallback.py` | 新增 | `FallbackReason`、`FallbackConfig`、`FallbackConfigError`、`FallbackError`、`RecoverableRecallError`、`RECOVERABLE_EXCEPTIONS`、`PopularFallbackStrategy` |
| `configs/strategy.yaml` | 修改 | 新增 `fallback` 段（`enabled/strategy/top_k/exclude_seen`）；`user_state` 段未变 |
| `src/strategy/__init__.py` | 修改 | 仅新增 fallback 相关导出；Batch 6.1/6.2.1 已有导出未删除或重命名 |
| `tests/test_popular_fallback.py` | 新增 | 72 项专项测试 |
| `docs/reports/batch6_2_2.md` | 新增 | 本报告 |
| `docs/reports/batch6_2_1.md` | 格式修改 | 当前 Ruff 0.17.6 会格式化 Markdown 代码块，为使 `ruff format --check .` 通过，仅将一处多行函数签名合并为单行；无内容变更 |

**未修改**：

- `src/recall/*`（含 `base.py`、`popular.py`、`service.py`、`fusion.py`）
- `src/ranking/*`、`src/evaluation/*`、`src/data/*`
- `src/strategy/base.py`、`config.py`、`context.py`、`result.py`、`sources.py`、
  `trace.py`、`user_state.py`
- `configs/config.yaml`、`configs/ranking.yaml`

---

## 3. 核心策略逻辑

### 3.1 状态判定

状态来源优先级：

1. `RecommendationContext.user_activity_level`（调用方显式指定）；
2. 未指定时，使用 `UserStateClassifier.classify(history, positive)`。

非法 `user_activity_level` 抛出 `FallbackError`，不静默降级。

### 3.2 直接兜底规则

| 用户状态 | 正反馈历史 | 行为 | `fallback_reason` |
|---|---|---:|---|
| `COLD_START` | 任意 | 直接热门兜底 | `cold_start_user` |
| `LOW_ACTIVITY` | `positive == 0` | 直接热门兜底 | `no_positive_history` |
| `LOW_ACTIVITY` | `positive >= 1` | 优先个性化，空/失败再兜底 | `empty_recall` / `recall_failure` |
| `NORMAL_ACTIVITY` | 任意 | 保留个性化结果，不兜底覆盖 | 无（`fallback_used=False`） |

### 3.3 上游交互

```python
strategy = PopularFallbackStrategy(
    popular_recommender,
    config=FallbackConfig.from_config(load_config("configs/strategy.yaml")),
    upstream=personalized_strategy,
)
result = strategy.recommend(context)
```

- `LOW_ACTIVITY` 且 `positive >= 1`：
  - 上游有结果 → 保留 `recommended_items`、`strategy_name`、`recall_sources`，
    仅追加一条 `SKIPPED` 决策 trace；
  - 上游为空 → `empty_recall` 热门兜底；
  - 上游抛出 `RecoverableRecallError` / `TimeoutError` → `recall_failure` 热门兜底，
    trace 记录 `error_type` 与脱敏后的 `error_message`。
- `NORMAL_ACTIVITY`：直接返回上游结果（追加 `SKIPPED` trace），即使为空也不覆盖。
- 缺少上游且需要个性化 → 抛出 `FallbackError`，避免把热门结果伪装成个性化结果。

### 3.4 热门结果构建

1. `popular_recommender.top_items(max_top_k)` 获取候选池（默认最多 100 条）。
2. 若 `exclude_seen=True`，通过 `RecallDataset.seen_movie_indices(user_index)`
   排除用户 Train 已看过的电影；未知用户视为空历史。
3. 去重、过滤不在电影映射中的 ID。
4. 按热门顺序保留，`final_rank` 从 1 连续编号。
5. 截断到 `min(config.top_k, context.request_top_k)`。
6. 每个 `RecommendationItem`：
   - `recall_contributions=(RecallContribution(source=POPULAR, rank, score),)`
   - `ranking_score=None`、`reranking_score=None`
   - `metadata={"fallback": True, "fallback_reason": ..., "score_source": "train_positive_users", "positive_users": ...}`

### 3.5 可恢复异常策略

```python
RECOVERABLE_EXCEPTIONS = (RecoverableRecallError, TimeoutError)
```

只有该元组内的异常触发兜底；`ValueError`、数据结构错误、程序缺陷等原样抛出。
该策略是可测试、可追踪的显式约定，而不是宽泛的 `except Exception`。

### 3.6 配置语义

- `enabled=True`：按上述规则输出热门兜底。
- `enabled=False`：不输出热门条目，返回空结果并写入 `SKIPPED` trace
  （`decision="fallback_disabled"`、`would_be_reason=...`），不静默伪装成功。
- `top_k` 必须为正整数，且不得大于 `PopularRecommender.max_top_k`；否则构造时
  抛出 `FallbackConfigError`。
- `strategy` 目前只支持 `"popular"`；其他值明确报错。
- 未配置 `fallback` 段时返回文档默认值。

---

## 4. 数据边界说明

- 热门度只来自 `PopularRecommender`，其构造依赖 `RecallDataset`；`RecallDataset.load`
  已校验 `user_history["split"] == "train"`，并只加载
  `train_interaction_matrix.npz` / `train_positive_matrix.npz`。
- `top_items()` 使用 `dataset.positive_counts`（Train 正反馈列计数），
  不使用 Validation/Test 交互。
- 已看过滤使用 `dataset.seen_movie_indices()`，即 Train 交互矩阵。
- 状态变化不会改变热门度：测试 `test_user_state_does_not_change_train_popularity`
  在冷启动、低活跃、正常活跃三种上下文调用前后比较 `top_items(10)`，结果完全一致。
- 仅交互、无正反馈的电影（测试中的电影 40）不会进入热门列表，证明热门度使用
  正反馈而非未来/全量交互。
- 冷启动通过隔离历史上下文模拟，未修改真实数据集的时间切分规则。

---

## 5. 测试结果

### 5.1 新增测试

`tests/test_popular_fallback.py`：**72 项全部通过**。

覆盖分组：

| 分组 | 内容 |
|---|---|
| 配置 | 默认值、`top_k`/布尔/`strategy` 非法值、未知字段、非映射、YAML 实际加载、`to_dict` JSON |
| A. 用户状态 | 冷启动、无正反馈低活跃、有正反馈低活跃保留个性化、空召回兜底、正常活跃不被覆盖、活动等级覆盖、非法活动等级 |
| B. 过滤 | 已看排除、去重、无效 ID、候选不足、空历史、`top_k` 与 `request_top_k` 截断、顺序与 rank |
| C. 数据边界 | Train 正反馈来源、仅交互电影不热门、状态变化不影响热门度、历史仅 Train |
| D. 异常 | 空热门列表、热门后端异常传播、可恢复异常兜底、`TimeoutError`、非预期异常传播、缺少上游、`top_k` 超限、构造参数校验、禁用配置、禁用时不吞可恢复异常 |
| E. 结果与 Trace | `fallback_used`/`fallback_reason`、来源标记、trace 字段、输出数与 trace 一致、不伪造个性化评分、JSON 序列化 |

### 5.2 完整验收

| 检查项 | 结果 |
|---|---|
| 新增专项测试 | `72 passed` |
| 完整 pytest | `648 passed in 19.80s` |
| 原有测试 | 576 项全部保留通过（648 = 576 + 72） |
| Ruff lint | `All checks passed!` |
| Ruff format check | `113 files already formatted` |
| pip check | `No broken requirements found.` |

---

## 6. 尚未完成的事项

1. **未实现完整 `RecommendationRouter`**：本批次只提供
   `direct_fallback_reason(context)` 与 `recommend(context)`，由后续路由层组合
   用户状态、召回、排序与兜底策略。
2. **未接入真实离线推荐流水线**：当前策略是可独立调用的组件，未修改
   `src/recall/service.py` 或新增端到端脚本。
3. **未实现电影状态识别、MMR、多样性重排**等后续能力。
4. **未做真实数据上的兜底覆盖率/收益评估**：属于 Batch 6.2.3 及之后工作。
5. 当前未提供多进程/批量兜底接口；如需批量生成，应由路由层逐用户调用。
6. `enabled=False` 时返回空结果并记录 trace，不抛异常；调用方需自行决定是否将
   空结果视为可接受状态。

---

## 7. 下一批建议（Batch 6.2.3）

1. 实现最小 `RecommendationRouter`：
   - 组合 `UserStateClassifier`、个性化召回策略与 `PopularFallbackStrategy`；
   - 统一构造 `RecommendationContext`；
   - 明确 `NORMAL_ACTIVITY`、`LOW_ACTIVITY`、`COLD_START` 的调用链。
2. 为路由层补充端到端测试：状态 → 召回 → 兜底 → 统一结果。
3. 增加离线评估脚本，统计各状态用户的兜底触发率、热门覆盖率与空结果率。
4. 评估是否需要在路由层统一 `model_versions`、`experiment_id` 与 trace 命名规范。
5. 保持 Train-only 边界，不引入 Validation/Test 参与热门度或路由阈值选择。

**Batch 6.2.2 完成，等待验收。**
