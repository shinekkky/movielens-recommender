# Batch 2 时间切分与数据泄漏检查报告

- 生成时间：2026-12-03 17:27:34
- 数据集：MovieLens 1M（Batch 1 `data/processed/ratings.parquet`）
- 切分策略：用户内部按 `(timestamp, movie_id)` 升序，`mergesort` 稳定排序
- 切分比例：Train 80% / Validation 10% / Test 10%
- 正反馈阈值：rating ≥ 4
- 最少用户交互前提：20 条
- 随机切分：未使用

## 1. 切分概况

| 集合 | 记录数 | 占比 | 用户数 | 电影数 | 正反馈数 | 正反馈占比 | 时间范围起点 | 时间范围终点 |
|---|---|---|---|---|---|---|---|---|
| train | 797,758 | 79.76% | 6,040 | 3,667 | 469,250 | 58.82% | 2000-04-25 23:05:32 | 2003-02-24 17:03:18 |
| validation | 99,692 | 9.97% | 6,040 | 3,367 | 53,006 | 53.17% | 2000-04-25 23:42:28 | 2003-02-25 15:48:25 |
| test | 102,759 | 10.27% | 6,040 | 3,448 | 53,025 | 51.60% | 2000-04-25 23:43:53 | 2003-02-28 17:49:50 |

- 三集合合并记录数：1,000,209，与 Batch 1 原始评分完全一致。
- 三集合用户覆盖：每个用户均同时出现在 Train、Validation、Test。
- 所有用户交互数满足至少 20 条；未过滤任何用户或评分。
- 总占比因每位用户独立使用 `int(n * ratio)` 截断而略偏离 80%/10%/10%；
  这是规则本身的舍入结果，三个集合记录数之和仍严格等于原表。
- 这是用户内时间切分，不是全局时间切分；因此不同集合的全局时间范围可以重叠，
  严格先后关系只要求在同一个用户内部成立。

### 用户记录数量分布

| 集合 | 最少 | P25 | 中位数 | P75 | P90 | 最多 |
|---|---|---|---|---|---|---|
| train | 16 | 35 | 76 | 166 | 320 | 1851 |
| validation | 2 | 4 | 10 | 21 | 40 | 231 |
| test | 2 | 5 | 10 | 21 | 40 | 232 |

`history_count` 与 Train 记录数相同；Validation/Test 只用于评估标签，不进入召回历史。

## 2. 稀疏矩阵

矩阵只使用 Train 数据构建。Validation/Test 交互没有写入训练矩阵。

| 矩阵 | 形状 | 非零元素 | 密度 | 稀疏度 | dtype |
|---|---|---|---|---|---|
| train_interaction_matrix | [6040, 3706] | 797,758 | 3.563927% | 96.436073% | float32 |
| train_positive_matrix | [6040, 3706] | 469,250 | 2.096341% | 97.903659% | float32 |

- 用户映射数量：6,040（覆盖全部有评分用户）。
- 电影映射数量：3,706（覆盖所有有评分电影）。
- 未评分目录电影保留在电影目录统计中，但不进入协同过滤矩阵。
- 另一个矩阵 `train_positive_matrix.npz` 只包含 Train 中 rating ≥ 4 的记录。

## 3. 用户覆盖与历史

| 指标 | 数值 |
|---|---:|
| 用户总数 | 6,040 |
| Train 覆盖用户数 | 6,040 |
| Validation 覆盖用户数 | 6,040 |
| Test 覆盖用户数 | 6,040 |
| 缺少任一集合的用户数 | 0 |
| 平均 Train 历史长度 | 132.1 |
| 最短 Train 历史 | 16 |
| 中位 Train 历史 | 76 |
| 最长 Train 历史 | 1851 |

用户历史 `user_history.parquet` **只包含 Train 记录**，每行包含
`user_id, movie_id, rating, timestamp, is_positive, split=train`。
Validation/Test 记录只作为评估标签，不进入召回历史过滤列表。

## 4. 电影覆盖与冷启动

| 指标 | 数值 |
|---|---|
| 目录电影数 | 3,883 |
| 有评分电影数 | 3,706 |
| 无评分目录电影数 | 177 |
| Train 出现电影数 | 3,667 |
| Validation 出现电影数 | 3,367 |
| Test 出现电影数 | 3,448 |
| Validation 未在 Train 出现电影数 | 16 |
| Validation 冷启动交互数 | 17 |
| Validation 冷启动正反馈交互数 | 5 |
| Validation 冷启动正反馈用户数 | 5 |
| Test 未在 Train 出现电影数 | 27 |
| Test 冷启动交互数 | 37 |
| Test 冷启动正反馈交互数 | 13 |
| Test 冷启动正反馈用户数 | 12 |
| Train 中 ≤10 次交互的长尾电影数 | 542 |
| Train 中 ≤50 次交互的长尾电影数 | 1,397 |
| Train 中 ≤10 次交互电影的交互占比 | 0.281% |

Train 中每部电影交互次数分布：

| 指标 | 数值 |
|---|---:|
| 最少 | 1 |
| P25 | 24 |
| 中位数 | 91 |
| P75 | 270 |
| P90 | 587 |
| 最多 | 3149 |

未在 Train 出现的 Validation/Test 电影没有被删除；它们保留在数据、
ID 映射与 `batch2_item_coverage.csv` 中，作为后续冷启动和覆盖率分析对象。
其中 Validation 冷启动正反馈 5 条，
占 Validation 全部正反馈的 0.0094%；
Test 冷启动正反馈 13 条，
占 Test 全部正反馈的 0.0245%。
由于训练矩阵没有这些电影的交互，协同过滤召回无法从 Train 学到它们，这是
需要如实报告的限制，而不是删除数据的理由。冷启动正反馈占比很小，说明
协同过滤在本数据集上仍有充分的训练信号，但不能因此忽略这批样本。

## 5. 相同时间戳边界

同一秒内可能有多条评分，因此同一 timestamp 可能跨越 Train/Validation 或
Validation/Test 边界。本阶段使用 `movie_id` 作为确定性二级排序键，并把这种
情况计入报告；它不被解释为严格的用户偏好先后关系。

| 边界 | 涉及用户数 | 左集合边界记录数 | 右集合边界记录数 |
|---|---:|---:|---:|
| Train / Validation | 3,045 | 6,106 | 5,836 |
| Validation / Test | 2,860 | 5,617 | 5,643 |

- 排序稳定性：每次切分均使用 `mergesort`，同一用户同一 timestamp 按 `movie_id`
  升序，结果可复现。
- 这些边界 tie 被作为告警性事实记录，而不是数据泄漏；关键泄漏检查仍要求
  Train 时间不晚于 Validation、Validation 时间不晚于 Test。
- 不能把相同 timestamp 的交互强行解释成“先发生/后发生”。

## 6. 数据泄漏检查

总体状态：**pass**

| 检查项 | 状态 | 级别 | 预期 | 实际 | 说明 |
|---|---|---|---|---|---|
| no_duplicate_or_cross_split_interactions | ✅ pass | error | {'duplicate_full_rows': 0, 'duplicate_user_movie_pairs': 0, 'cross_split_pair_overlaps': 0} | {'duplicate_full_rows': 0, 'duplicate_user_movie_pairs': 0, 'cross_split_pair_overlaps': {'train_validation': 0, 'train_test': 0, 'validation_test': 0}} |  |
| exact_reconstruction_of_original_ratings | ✅ pass | error | 1000209 | 1000209 | Concatenated split rows equal the original rating table |
| train_timestamp_not_after_validation_per_user | ✅ pass | error | 0 | 0 | max(train.timestamp) <= min(validation.timestamp) for every user |
| validation_timestamp_not_after_test_per_user | ✅ pass | error | 0 | 0 | max(validation.timestamp) <= min(test.timestamp) for every user |
| train_matrix_contains_only_train_interactions | ✅ pass | error | {'holdout_cells_nonzero': 0, 'train_cells_missing': 0, 'matrix_nnz': 797758} | {'holdout_cells_nonzero': 0, 'unmapped_holdout_ids': 0, 'train_cells_missing': 0, 'unmapped_train_ids': 0, 'matrix_nnz': 797758} |  |
| positive_matrix_is_train_positive_only | ✅ pass | error | {'positive_threshold': 4, 'train_positive_rows': 469250, 'positive_matrix_nnz': 469250, 'holdout_positive_cells_nonzero': 0} | {'train_positive_rows': 469250, 'validation_positive_rows': 53006, 'test_positive_rows': 53025, 'positive_matrix_nnz': 469250, 'holdout_positive_cells_nonzero': 0, 'nonpositive_train_cells_nonzero': 0} |  |
| id_mappings_roundtrip_and_matrix_shape | ✅ pass | error | {'matrix_shape': [6040, 3706], 'user_roundtrip_errors': 0, 'movie_roundtrip_errors': 0} | {'matrix_shape': [6040, 3706], 'user_roundtrip_errors': 0, 'movie_roundtrip_errors': 0, 'all_original_users_mapped': True, 'all_original_movies_mapped': True} |  |
| matrices_match_train_parquet | ✅ pass | error | {'interaction_nnz': 797758, 'positive_nnz': 469250} | {'interaction_nnz': 797758, 'positive_nnz': 469250} | CSR indptr/indices/data reconstructed independently from Train |
| matrix_coordinates_align_with_original_ids | ✅ pass | error | {'interaction_coordinate_count': 797758, 'positive_coordinate_count': 469250} | {'interaction_coordinate_count': 797758, 'positive_coordinate_count': 469250} |  |
| every_user_in_all_three_splits | ✅ pass | error | 6040 | {'train': 6040, 'validation': 6040, 'test': 6040} |  |
| deterministic_timestamp_ordering | ✅ pass | error | {'ordering_violations': 0, 'sort': ['user_id', 'timestamp', 'movie_id']} | {'ordering_violations': {'train': 0, 'validation': 0, 'test': 0}} | Each split must be sorted by user_id, timestamp, movie_id with movie_id as the deterministic tie-breaker. |
| same_timestamp_boundary_ties | ⚠️ warn | warning | reported, not interpreted as strict precedence | {'train_validation_tie_users': 3045, 'validation_test_tie_users': 2860, 'tie_breaker': 'movie_id'} | Equal timestamps crossing split boundaries are counted and reported; they are not treated as leakage or strict user-preference order. |

关键泄漏检查失败会中止 Batch 2 流程，不写出训练矩阵等核心产物。
完整机器可读结果见 `reports/experiment_results/batch2_leakage_checks.json`。

## 7. 产物清单

| 产物 | 相对路径 |
|---|---|
| train | data/split/train.parquet |
| validation | data/split/validation.parquet |
| test | data/split/test.parquet |
| train_positive | data/split/train_positive.parquet |
| validation_positive | data/split/validation_positive.parquet |
| test_positive | data/split/test_positive.parquet |
| user_history | data/split/user_history.parquet |
| train_interaction_matrix | data/split/train_interaction_matrix.npz |
| train_positive_matrix | data/split/train_positive_matrix.npz |
| user_id_mapping | data/split/user_id_mapping.json |
| movie_id_mapping | data/split/movie_id_mapping.json |
| split_summary_csv | reports/experiment_results/batch2_split_summary.csv |
| user_split_stats_csv | reports/experiment_results/batch2_user_split_stats.csv |
| item_coverage_csv | reports/experiment_results/batch2_item_coverage.csv |
| leakage_checks_json | reports/experiment_results/batch2_leakage_checks.json |
| metadata | data/split/split_metadata.json |

## 8. 结论与 Batch 3 前置条件

1. 每个用户独立执行 80%/10%/10% 时间切分，三个集合合并后精确还原
   1,000,209 条原始评分。
2. Train/Validation/Test 之间没有重复交互，用户时间边界满足
   Train ≤ Validation ≤ Test。
3. 训练交互矩阵和正反馈矩阵只来自 Train；Validation/Test 没有进入召回矩阵。
4. 用户/电影映射可逆，矩阵坐标与 Parquet 记录一致。
5. 存在相同 timestamp 跨切分边界的情况，已按 `movie_id` 稳定排序并记录；
   后续评估不应把它解释为严格时间先后。
6. 未观察的电影评分或未出现电影没有被定义为负反馈；负样本策略需在后续
   模型训练阶段明确设计。
7. 只有通过全部关键泄漏检查，才允许进入 Batch 3 召回实验。

## 9. 复现命令

```bash
python scripts/run_batch2_split.py
python -m pytest tests/ -q
```
