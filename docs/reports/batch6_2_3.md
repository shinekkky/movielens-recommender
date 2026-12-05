# Batch 6.2.3 RecommendationRouter 完成报告

- **完成日期**：2026-12-05
- **项目目录**：`算法/MovieLens-Recommender`
- **阶段性质**：Batch 6.2.3 实现；未修改 Batch 1–5 召回/排序算法、Batch 6.1
  数据契约、Batch 6.2.1 分类器阈值、Batch 6.2.2 兜底策略行为、数据切分与
  `BaseRecommender`。
- **数据边界**：Router 与统计器不读取任何数据文件；状态识别只使用
  `RecommendationContext` 的两个 Train-only 计数。
- **Git 状态**：改动均位于 `MovieLens-Recommender` 仓库；RepoPilot 未被触碰。

---

## 1. 开发前审计

基于真实代码确认的接口依赖（全部在本会话中逐文件核对）：

| 依赖 | 实际接口 | Router 使用方式 |
|---|---|---|
| `RecommendationContext` | frozen dataclass；`user_activity_level: str \| None`、`request_top_k`、两个 Train-only 计数 | 状态识别与请求校验的输入 |
| `RecommendationResult` | `fallback_used/fallback_reason/execution_trace/model_versions/recall_sources`；空结果必须有 trace 或 reason | 委托返回值；Router 以 `dataclasses.replace` 追加 trace |
| `BaseRecommendationStrategy` | 抽象 `recommend(context)` + `strategy_name` | 个性化策略类型；Router 自身也实现它 |
| `UserStateClassifier` | `classify(history, positive)`；`.config` 冻结可比 | 显式状态识别（纯计算） |
| `PopularFallbackStrategy` | `recommend()` 已内置 6.2.2 路由表；`upstream` 注入个性化 | 兜底与"个性化+兜底"路由的执行者 |
| `FallbackConfig` | `enabled/strategy/top_k/exclude_seen` | 经由 fallback 生效，Router 不重复实现 |
| `StageTrace` | FAILED 必须带 error 信息；metadata 禁止覆盖核心字段；错误消息自动脱敏 | 五类编排 trace |
| `RecallService` / `PopularRecommender` | Train-only 热门度 | 仅由 fallback 间接使用，Router 不直接依赖 |

关键结论：Batch 6.2.2 的 `PopularFallbackStrategy.recommend()` 已经实现与本批次
完全一致的路由表（冷启动/无正反馈→直接热门；低活跃有正反馈→上游成功保留、
空→兜底、可恢复异常→兜底；正常活跃→透传）。Router 因此选择**编排委托**而非
复制逻辑。

## 2. Router 架构设计

```
RecommendationRouter (BaseRecommendationStrategy 子类，可被上层继续组合)
 ├─ resolve_state(): context.user_activity_level 优先，否则 UserStateClassifier
 ├─ route_for(): Route 枚举（direct_fallback / personalized_with_fallback / personalized）
 ├─ 执行委托：
 │    direct_fallback            → fallback.recommend(context)   （热门只构建一次）
 │    personalized_with_fallback → fallback.recommend(context)   （上游只跑一次）
 │    personalized               → personalized.recommend(context)（异常透传、空结果保留）
 ├─ Trace 编排（五类阶段，不虚构执行）：
 │    user_state_classification → strategy_selection → [delegated traces]
 │    → personalized_recall → fallback_decision → final_result
 ├─ 结果规整：replace(result, request_top_k=..., experiment_id=...) 追加 trace，
 │    原结果对象不被修改
 ├─ 异常路径：附加 FAILED trace 到异常对象的 router_traces 属性后原样 re-raise
 └─ RouteStatisticsRecorder（可选）：离线模拟统计
```

构造不变量（违反即 `RouterConfigError`）：

- `fallback.upstream` 必须与 Router 的 `personalized` 是同一实例（保证
  "个性化+兜底"路由中个性化策略只跑一次、来源一致）；
- Router 与 fallback 的状态分类器阈值配置必须一致（保证路由判定一致）；
- `personalized` / `fallback` / `config` / `stats` 类型严格校验。

## 3. 路由规则实现

| 状态 | 条件 | Route | 行为 | 最终来源 |
|---|---|---|---|---|
| `COLD_START` | 任意 | `direct_fallback` | 委托 fallback 直接热门 | Popular |
| `LOW_ACTIVITY` | positive == 0 | `direct_fallback` | 委托 fallback 直接热门 | Popular |
| `LOW_ACTIVITY` | positive >= 1 | `personalized_with_fallback` | 委托 fallback：上游成功→保留；空→`empty_recall` 兜底；`RecoverableRecallError`/`TimeoutError`→`recall_failure` 兜底 | 个性化或 Popular |
| `NORMAL_ACTIVITY` | 任意 | `personalized` | 直接调用个性化；结果（含空）原样保留；异常透传，不兜底 | 个性化 |

- 复用 6.2.2 的可恢复异常策略（`RecoverableRecallError`、`TimeoutError`），
  未复制其兜底逻辑；配置错误、数据结构错误、程序缺陷一律向上抛出。
- `NORMAL_ACTIVITY` 不兜底：与 6.2.2 语义和本批次路由表（仅低活跃行标注
  "失败时兜底"）一致。
- `max_request_top_k`（默认 100，与 `recommendation.max_top_k` 对齐）超限的
  请求以 `RouterError` 明确拒绝，不静默截断。

## 4. 修改文件清单

| 文件 | 操作 | 说明 |
|---|---|---|
| `src/strategy/router.py` | 新增 | `Route`、`RouterConfig(Error)`、`RouterError`、`RouteStatisticsRecorder`、`RecommendationRouter` |
| `configs/strategy.yaml` | 修改 | 新增 `router` 段（`max_request_top_k: 100`）；`user_state`/`fallback` 段未变 |
| `src/strategy/__init__.py` | 修改 | 新增 router 相关导出，已有导出未删除或重命名 |
| `tests/test_recommendation_router.py` | 新增 | 65 项专项测试 |
| `docs/reports/batch6_2_3.md` | 新增 | 本报告 |

**未修改**：`src/recall/*`、`src/ranking/*`、`src/evaluation/*`、`src/data/*`、
`src/strategy/fallback.py`、`src/strategy/user_state.py` 及 Batch 6.1 其余模块、
`configs/config.yaml`、`configs/ranking.yaml`。

## 5. 测试结果

`tests/test_recommendation_router.py`：**65 项全部通过**。

覆盖对照（任务书第 9 节 20 项要求全部覆盖）：

| 要求 | 测试 |
|---|---|
| 1–4 四种状态路由 | `test_route_for_matches_routing_table` + 各状态端到端用例 |
| 5 个性化成功 | `test_low_activity_with_positives_preserves_personalization` |
| 6 个性化为空 | `test_low_activity_empty_recall_falls_back_once` |
| 7 可恢复异常 | `test_low_activity_recoverable_failure_falls_back` |
| 8 不可恢复传播 | `test_normal_activity_unrecoverable_error_propagates`（异常类型不变，`router_traces` 含 FAILED trace） |
| 9 fallback 被正确调用 | 冷启动/无正反馈端到端（`CountingFallback.calls == 1`） |
| 10 不重复调用兜底 | `fallback.calls == 1`、`len(personalized.calls) == 1`（空召回路径） |
| 11/12 Trace 顺序与状态 | 三个路由的 stage 顺序断言 + 时间戳非递减 + 各阶段状态断言 |
| 13 结果来源 | Popular 路由 `recall_sources == (POPULAR,)`；个性化路由保留 ITEM_CF |
| 14 已看过滤 | 冷启动模拟用户 1 → 仅返回 [30] |
| 15 top_k 限制 | `request_top_k=2` 截断；超 `max_request_top_k` 拒绝；违规策略被 surface |
| 16 模型版本/策略信息保留 | `model_versions`、`strategy_name`、`recall_sources` 断言 |
| 17 配置非法 | `RouterConfig` / wiring / 统计器参数校验 |
| 18 状态识别不读 Validation/Test | `resolve_state` 与纯计算分类器逐点一致 |
| 19 不修改上下文 | 请求前后 context 字段断言 + 上游结果对象不被修改 |
| 20 正常活跃不被覆盖 | 保留个性化结果；空结果也保留 |

完整验收：

| 检查项 | 结果 |
|---|---|
| 新增专项测试 | `65 passed` |
| 完整 pytest | `713 passed in 42.55s` |
| 原有测试 | 648 项全部保留通过（713 = 648 + 65） |
| Ruff lint | `All checks passed!` |
| Ruff format check | `116 files already formatted` |
| pip check | `No broken requirements found.` |

## 6. 数据边界说明

- Router 与 `RouteStatisticsRecorder` 不执行任何 I/O：状态识别只用
  `context.user_history_count` / `user_positive_history_count`（请求时点前可用的
  Train-only 计数）或调用方显式写入的 `user_activity_level`。
- 热门度与已看过滤仍全部由 6.2.2 的 `PopularFallbackStrategy` 经
  Train-only `RecallDataset` 完成，Validation/Test 不参与。
- 统计器的 `catalog_size` 由调用方显式传入（测试中为 4），不隐式读取数据。
- 状态阈值校验强制 Router 与 fallback 使用相同配置，防止两条判定路径分叉。

## 7. 已知限制

1. **统计为离线模拟**：`RouteStatisticsRecorder` 输出显式标注
   `kind: offline_simulation`；本项目无线上流量，任何比率不得描述为线上效果。
2. `NORMAL_ACTIVITY` 用户的个性化召回发生可恢复异常时不兜底（保持 6.2.2
   语义）；异常连同编排 trace 原样上抛，由调用方决定降级策略。
3. Router 对"个性化+兜底"路由委托 fallback 执行，因此个性化召回的中间
   过程 trace 由 fallback 生成；Router 只在结果上追加汇总阶段。
4. 异常路径通过 `exc.router_traces` 属性附加编排轨迹；若上游抛出定义了
   `__slots__` 的异常类型则属性附加会失败（本项目中未出现该类异常）。
5. `RouteStatisticsRecorder` 是进程内可变对象，未做持久化与并发保护。
6. 未接入端到端推荐流水线脚本；Router 目前以组件形式提供并由测试驱动。
7. `router_traces` 中的个性化召回汇总 trace 依赖 fallback 结果携带的
   `fallback_used/fallback_reason` 事实回读；若未来 fallback 语义变化，
   需同步更新汇总逻辑（已用一致性守卫与测试固定）。

## 8. 下一批建议（Batch 6.3 及之后）

1. 将 Router 接入离线评估流水线：在 Train/Validation 协议上批量路由
   （仍不得用 Test 调参），产出各状态命中率/NDCG 对比与兜底触发率报告。
2. 为 `RouteStatisticsRecorder` 增加导出（JSON/parquet）与按实验分组的
   聚合能力。
3. 评估 `NORMAL_ACTIVITY` 可恢复异常是否允许降级兜底（需产品语义确认，
   并补充对应测试）。
4. 视需要把 Router 配置接入现有实验框架（experiment_id 贯通已在结果中
   支持）。
5. 不提前实现电影状态识别、多样性与重排能力。

**Batch 6.2.3 完成，等待验收。按要求停止，不自动开始 Batch 6.3。**
