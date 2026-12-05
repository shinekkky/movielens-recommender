# Batch 6.2.4 RecommendationRouter 离线评估 完成报告

- **完成日期**：2026-12-05
- **项目目录**：`算法/MovieLens-Recommender`
- **实验性质**：离线模拟实验（无线上流量），所有比率均为离线回放统计，
  不得解读为线上效果。
- **数据边界**：仅加载 `train.parquet`、`validation.parquet` 与
  `RecallDataset.load` 的 Train 工件；**Test 工件零加载**（见
  `src.evaluation.router_pipeline.PIPELINE_ARTIFACTS`）。
- **运行入口**：`python scripts/run_batch6_2_4_evaluation.py`（全量 5789 用户 ×
  8 窗口 × 3 方案，301.9 秒）。
- **Git 状态**：改动均位于 `MovieLens-Recommender` 仓库；RepoPilot 未触碰。

---

## 1. 实验目标

用真实离线实验回答：RecommendationRouter 相比纯热门基线与纯个性化召回，

1. 是否改善整体推荐覆盖（Coverage）；
2. 是否降低空结果率；
3. 是否损害正常活跃用户的个性化效果；
4. 热门兜底对低活跃用户有何影响；
5. 哪些指标提升、哪些没有提升。

## 2. 开发前审计（结论）

| 审计项 | 结论 |
|---|---|
| 现有评估入口 | `RecallEvaluator`（Validation 正反馈标签、eligible 用户判定、unmapped/unsupported 记账）；Batch 4/5 均以 `split_dir/validation.parquet` 为标签源 |
| 滚动窗口 | `build_global_windows`（`configs/ranking.yaml` quantiles 0.10–0.80，共 8 个全局 Train cutoff；`history` 严格早于 cutoff，`assert_window_boundary` 断言边界） |
| Router 接口 | `RecommendationRouter(personalized, fallback, *, config, user_state_classifier, stats)`；`fallback.upstream` 必须与 personalized 同实例 |
| Context 构造 | 需要 user_id、请求时点 history/positive 计数、request_top_k |
| 个性化召回接口 | Batch 4 组件：`PopularRecommender/ItemCFRecommender/UserCFRecommender/ALSRecommender` + `fuse_rrf_arrays`（免训练） |
| 兜底数据依赖 | `PopularFallbackStrategy` 仅依赖窗口 `RecallDataset`（Train 正反馈矩阵 + seen 索引） |
| 指标计算 | `src/evaluation/metrics.py`：`user_metrics`（Recall/Precision/NDCG/HitRate）+ `coverage_at_k`；空列表返回 0 而非 None，天然保留空结果样本 |
| 结果保存 | `save_csv/save_json`（`src/utils/io.py`）+ `ExperimentTracker`（experiment.json/run.log） |
| 训练边界 | Batch 5 LR/LightGBM 的训练标签来自各窗口未来 Train 切片——对早期请求时点构成泄漏，**本批次不复用排序模型**（见局限性） |

发现的一个**关键公平性问题**（已在适配层解决，未修改任何核心模块）：
`BaseRecommender.recommend` 对零历史用户有 no-history short-circuit（返回空）。
若 Popular 基线直接走该接口，冷用户的空结果会来自"服务层行为"而非热门推荐
本身的能力。基线方案改用与兜底完全相同的用户无关 `top_items()` API 服务冷
用户（已看过滤为空集，结果一致），使对照隔离的是"路由"而非"服务短路"。
`BaseRecommender` 本身零修改。

## 3. 评估架构

```
train.parquet ─► build_global_windows（复用，8 窗口，Train-only cutoff）
                window.history            = 请求时点前 Train 历史
                window.history_dataset    = 全量 ID 映射 + 窗口矩阵
                        │
   compute_request_states(history, UserStateClassifier(20/1), user_ids=eligible)
                        │
   每窗口三方案（同一 eligible 用户集合、同一 request_top_k=20、同一窗口 universe）：
     A popular_baseline     : PopularRecommender@window（冷用户走 top_items）
     B personalized_fusion  : 4 源 ALS/ItemCF/UserCF/Popular@window + fuse_rrf_arrays
                              （B 与 C 共享同一 WindowFusionStrategy 实例与
                               按用户源缓存，保证同一用户只计算一次）
     C router               : RecommendationRouter(fusion, PopularFallbackStrategy@window)
                        │
   标签 = Validation 正反馈（RecallEvaluator.relevant，仅评估用）
   指标 = user_metrics @ {10, 20} + coverage_at_k（universe = 窗口 Train 正反馈 item 数）
                        │
   reports/experiments/batch6_2_4/（每窗口 CSV/JSON + 总体汇总 + ExperimentTracker）
```

## 4. 数据边界

- **Train**：训练各窗口 ALS；计算 Popular 热门度；构建用户历史与请求时点
  状态；构建召回候选。全部经 `window.history` / `window.history_dataset`。
- **Validation**：仅作为评估标签（`RecallEvaluator.relevant`）。状态判定函数
  `compute_request_states` 不接受任何 Validation 输入（结构上不可能泄漏）；
  热门度与召回只读窗口矩阵。
- **Test**：零加载。`PIPELINE_ARTIFACTS` 白名单不含 test 工件，脚本与管线
  模块均无 test 引用；run_metadata.json 记录 `test_artifacts_loaded: false`。
- 用户状态阈值沿用 `configs/strategy.yaml`（20/1），未调参。

## 5. 对照组设计

| 方案 | 内容 | 空结果处理 |
|---|---|---|
| A `popular_baseline` | 窗口热门 Top-20（冷用户经 `top_items` 服务） | 全部服务，empty=0 |
| B `personalized_fusion` | 窗口 4 源 RRF 融合 Top-20 | 无兜底：冷/无历史用户为空 |
| C `router` | 状态路由 + B 个性化 + Train-only 热门兜底 | 兜底填充，empty=0 |

- 相同点：eligible 用户集合（5789）、请求时点（8 个相同 cutoff）、
  request_top_k=20、评估口径（同 `user_metrics`/dedupe）、覆盖分母（窗口
  universe；池化时为全量 Train 正反馈 item 数）、ALS 超参（config.yaml，seed 42）。
- B 与 C 的个性化路径是**同一策略实例、同一按用户源缓存**——C 的个性化输出
  与 B 逐项一致，差异只能来自路由与兜底。
- 排序条件：三者均为"召回列表截断 @20"，无排序模型（见局限性第 1 条）。
- 无结果用户不从样本删除：空列表按 0 命中计入平均指标并单独计数。

## 6. 总体指标对比（46,312 请求 = 5789 用户 × 8 窗口）

| 指标 | A Popular | B Fusion | C Router | C vs B | C vs A |
|---|---:|---:|---:|---:|---:|
| Recall@10 | 0.0469 | 0.0669 | **0.0711** | +6.3% | +51.6% |
| Recall@20 | 0.0894 | 0.1116 | **0.1200** | +7.5% | +34.2% |
| NDCG@10 | 0.0537 | 0.0686 | **0.0725** | +5.7% | +35.0% |
| NDCG@20 | 0.0656 | 0.0815 | **0.0868** | +6.5% | +32.3% |
| Precision@10 | 0.0409 | 0.0491 | **0.0518** | +5.5% | +26.7% |
| Precision@20 | 0.0365 | 0.0424 | **0.0450** | +6.1% | +23.3% |
| HitRate@10 | 0.2456 | 0.2926 | **0.3139** | +7.3% | +27.8% |
| HitRate@20 | 0.3689 | 0.4118 | **0.4457** | +8.2% | +20.8% |
| Coverage@10 | 0.0387 | **0.1195** | **0.1195** | ±0 | ×3.1 |
| Coverage@20 | 0.0592 | **0.2092** | **0.2092** | ±0 | ×3.5 |
| 空结果率 | 0.0000 | **0.1289** | **0.0000** | −12.89pp | ±0 |
| 平均列表长度 | 20.00 | 17.42 | 20.00 | +2.58 | ±0 |

（覆盖率相对提升倍数以 A 为基准。）

**回答核心问题：**

1. **覆盖改善**：是，但来自个性化路径而非兜底——Router 的覆盖率与 B 完全
   相同（0.1195/0.2092），是 Popular 基线的 3.1–3.5 倍。兜底本身只输出热门
   头部，不扩大覆盖。
2. **空结果率**：B 的 12.89% 空结果（全部来自冷启动请求）被 Router 完全
   消除，同时未把 Popular 伪装成个性化（结果层标记 fallback 与来源）。
3. **是否损害正常活跃用户**：没有。Router 与 B 在 NORMAL_ACTIVITY 池化指标
   **逐位一致**（R@10=0.0700、NDCG@10=0.0784），路由对正常用户零干预。
4. **兜底对低活跃用户的影响**：有正反馈历史的低活跃用户全部走个性化
   （3424 请求，池化 R@10=0.1494，是 Popular 的 2.3 倍）；其中融合召回从未
   返回空（empty_recall 触发 0 次），兜底在该状态实际未被消费。
5. **提升/未提升清单**：Recall/NDCG/Precision/HitRate 全部提升（+5.5% 至
   +8.2% 相对 B）；**覆盖率没有提升**（与 B 持平）；列表长度不变（20）。

## 7. 分用户状态指标（池化，@10 / @20）

| 状态 | 方案 | 用户数 | 请求数 | R@10 | R@20 | NDCG@10 | NDCG@20 | HitRate@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| COLD_START | A | 3799 | 5968 | 0.0328 | 0.0653 | 0.0296 | 0.0365 | 0.1649 |
| COLD_START | B | 3799 | 5968 | **0.0000** | **0.0000** | 0.0000 | 0.0000 | 0.0000 |
| COLD_START | C | 3799 | 5968 | 0.0328 | 0.0653 | 0.0296 | 0.0365 | 0.1649 |
| LOW_ACTIVITY | A | 566 | 3435 | 0.0641 | 0.1378 | 0.0371 | 0.0493 | 0.1144 |
| LOW_ACTIVITY | B | 566 | 3435 | **0.1494** | 0.2073 | 0.0835 | 0.0919 | 0.2300 |
| LOW_ACTIVITY | C | 566 | 3435 | **0.1494** | 0.2073 | 0.0835 | 0.0919 | 0.2300 |
| NORMAL_ACTIVITY | A | 5323 | 36909 | 0.0476 | 0.0887 | 0.0591 | 0.0680 | 0.2709 |
| NORMAL_ACTIVITY | B | 5323 | 36909 | **0.0700** | 0.1208 | 0.0784 | 0.0864 | 0.3458 |
| NORMAL_ACTIVITY | C | 5323 | 36909 | **0.0700** | 0.1208 | 0.0784 | 0.0864 | 0.3458 |

- **COLD_START**：B 全为 0（冷用户无历史，融合短路）；C 与 A **逐位一致**
  （R@10=0.0328）——兜底输出 == 基线输出的一致性校验在真实数据上通过。
- **LOW_ACTIVITY**：C == B（个性化完全保留），相对 A 的 Recall 提升 2.3 倍；
  11 条 positive=0 请求直接兜底。
- **NORMAL_ACTIVITY**：C == B，路由零干预；相对 A 提升 47%（R@10）。
- 冷启动真实性：w1/w2 存在大量**真实**零历史用户（3799/2153），w3–w8 仅
  1–5 个（首个交互晚于 cutoff 的用户）。未通过修改切分制造或消除冷启动。

## 8. 兜底触发统计（RouteStatisticsRecorder，离线模拟）

| 统计 | 值 |
|---|---|
| 请求总数 | 46312（用户数 ≤ 46312；同一用户可出现在多个窗口） |
| `direct_fallback` 路由 | 5979（12.9%） |
| `personalized_with_fallback` 路由 | 3424（7.4%） |
| `personalized` 路由 | 36909（79.7%） |
| 兜底原因 `cold_start_user` | 5968 |
| 兜底原因 `no_positive_history` | 11 |
| 兜底原因 `empty_recall` | **0**（有正反馈的低活跃用户融合召回从未为空） |
| 兜底原因 `recall_failure` | 0 |
| Router 输出条数分布 | {20: 46312}（全部填满 20 条） |
| B 方案输出条数 | 平均 17.42（冷请求贡献空列表） |

分状态兜底触发率（C 方案）：COLD_START 100%、LOW_ACTIVITY 0.3%（11/3435）、
NORMAL_ACTIVITY 0%。用户数/请求数/条目数三类口径在
`aggregate_summary.json` 中分列（`users`、`requests`、`items_returned`）。

## 9. 各窗口表现（R@10 与空结果率）

| 窗口 | cutoff | 冷启动用户 | B 空结果率 | A R@10 | B R@10 | C R@10 | C 兜底请求 |
|---|---|---:|---:|---:|---:|---:|---:|
| global_q0.10 | 965644159 | 3799 | 0.6562 | 0.0390 | 0.0233 | **0.0466** | 3800 |
| global_q0.20 | 974584385 | 2153 | 0.3719 | 0.0430 | 0.0475 | **0.0577** | 2154 |
| global_q0.30 | 983524612 | 5 | 0.0009 | 0.0482 | 0.0762 | **0.0763** | 7 |
| global_q0.40 | 992464838 | 4 | 0.0007 | 0.0487 | 0.0771 | **0.0772** | 6 |
| global_q0.50 | 1001405065 | 3 | 0.0005 | 0.0489 | 0.0770 | 0.0770 | 5 |
| global_q0.60 | 1010345292 | 2 | 0.0003 | 0.0490 | 0.0778 | 0.0778 | 3 |
| global_q0.70 | 1019285518 | 1 | 0.0002 | 0.0491 | 0.0779 | 0.0779 | 2 |
| global_q0.80 | 1028225745 | 1 | 0.0002 | 0.0491 | 0.0783 | 0.0783 | 2 |

Router 的收益集中在存在真实冷用户的早期窗口（w1 较 B +100%，w2 +21%）；
冷用户消失后 Router ≈ B（差距 ≤0.1%）。每窗口独立 CSV/JSON 已保留于
`reports/experiments/batch6_2_4/window_{1..8}_*.csv`。

## 10. 结果分析

1. **Router 有效的机制是"消除冷用户空结果"**：B→C 的全部指标提升都可归因
   于 5968 条冷启动请求从空列表变为热门列表（C 在冷启动态与 A 逐位一致，
   在其余状态与 B 逐位一致）。这验证了路由的价值边界：**在个性化可用时
   保留个性化，不可用时提供诚实的热门降级**。
2. **Router 不掩盖个性化价值**：低活跃（有正反馈）用户上个性化召回
   （R@10=0.1494）显著优于热门（0.0641），路由 100% 保留了这一优势。
3. **覆盖率结论需要精确表述**：Router 相对 Popular 基线覆盖 ×3.1–3.5，
   但这来自融合召回；兜底本身不扩大覆盖。若业务目标是覆盖，应改进
   个性化召回而非兜底。
4. **实验未触发的路径**：`empty_recall` 与 `recall_failure` 在真实数据上
   为 0——低活跃用户的融合召回始终非空。空召回兜底逻辑目前仅由单元测试
   覆盖，真实收益未知。
5. **Popular 基线并非可忽略**：冷启动态 R@10=0.0328 已接近常态用户热门
   水平（0.0476），说明头部热门对新用户是合理的默认策略。

## 11. 局限性

1. **未包含排序模型**：B/C 的个性化路径为 RRF 融合召回。Batch 5 的
   LR/LightGBM 训练标签取自各窗口未来 Train 切片，若按请求时点回放会对
   早期窗口泄漏；本批次未训练新排序模型，也未修改任何算法参数。因此本
   实验衡量的是**召回+路由**层，不是完整排序管线。
2. **离线模拟**：无线上流量；"用户状态"由窗口 cutoff 处的 Train 历史回放，
   请求次数=用户×窗口，非真实会话。
3. **标签选择偏差**：Validation 正反馈来自全局用户内时间切分末段，窗口
   cutoff 与标签期的时间间隔随窗口不同（w1 的标签期远晚于其请求时点），
   各窗口指标的时间跨度不可直接横比。
4. **每窗口独立 ALS**：窗口正反馈矩阵小于全量 Train，ALS 质量随窗口变化；
   未做超参调整（遵守"不修改推荐算法参数"）。
5. **unsupported 标签**：30 条 Validation 正反馈落在无 Train 正反馈的电影上，
   任何 Train-only 方案都无法命中，构成指标上限的诚实损耗（记账已输出）。
6. **users_total 合并口径**：跨窗口合并的唯一用户数为各窗口之和的上界
   （`route_summary.users_total_note` 已注明）。
7. **单次运行**：配置固定（seed 42、无采样），管线级可复现由单元测试覆盖；
   全量重跑约 5 分钟，未做多次重复的方差估计。

## 12. 下一步建议（不自动执行）

1. 引入无泄漏的排序对比：以请求时点前数据训练（如仅用窗口 1–4 标签训练、
   在窗口 5–8 回放），再评估 Router+排序的完整管线。
2. 对 `empty_recall` 兜底路径做针对性压力测试（构造更稀疏的窗口或提高
   `min_positive_users`），量化其在真实分布外的收益。
3. 将 `aggregate_summary.json` 中的兜底率与覆盖率纳入 Batch 6.3 的监控
   口径；考虑为 recorder 增加跨窗口唯一用户精确合并。
4. 评估低活跃阈值（20/1）对兜底触发率与指标的敏感性（需独立实验，不随
   本批次结论调整）。

---

## 附：交付与验收

| 检查项 | 结果 |
|---|---|
| 新增测试 `tests/test_router_pipeline.py` | 25 passed |
| 完整 pytest | **738 passed in 38.79s**（713 基线全部保留） |
| Ruff lint | `All checks passed!` |
| Ruff format check | `120 files already formatted` |
| pip check | `No broken requirements found.` |
| 全量实验 | `python scripts/run_batch6_2_4_evaluation.py`，301.9s，exit 0 |
| 复现方式 | 同命令重跑（seed 固定、无随机采样）；工件写入 `reports/experiments/batch6_2_4/` |

**修改文件清单**：

| 文件 | 操作 |
|---|---|
| `src/evaluation/router_pipeline.py` | 新增：离线路由评估管线（状态计算、三方案构建、窗口评估、聚合） |
| `scripts/run_batch6_2_4_evaluation.py` | 新增：实验入口（8 窗口 × 3 方案全量评估） |
| `src/strategy/router.py` | 修改：`RouteStatisticsRecorder` 最小向后兼容扩展（route/兜底原因计数 + summary 字段；Router 自动上报 route） |
| `tests/test_router_pipeline.py` | 新增：25 项管线测试 |
| `configs/strategy.yaml`、Batch 1–5 模块、`BaseRecommender`、切分 | **未修改** |
| `reports/experiments/batch6_2_4/*` | 新增：8 窗口 × (metrics/state_metrics/route_statistics) + overall/aggregate/performance/run_metadata |

**Batch 6.2.4 完成，等待验收。按要求停止：不自动开始排序优化，未修改任何
推荐算法参数。**
