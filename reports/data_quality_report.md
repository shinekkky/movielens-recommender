# Batch 1 数据质量与统计报告

- 生成时间：2026-12-03 17:27:28
- 数据集：MovieLens 1M（`data/raw/ml-1m`）
- 随机种子：42
- 正反馈标签规则：评分 ≥ 4 视为正反馈（本次仅统计，不用于训练）
- 配置文件：`configs/config.yaml`

## 1. 运行环境

| 组件 | 版本/路径 |
|---|---|
| Python | 3.14.7 |
| 解释器 | C:\Python314\python.exe |
| 平台 | Windows-11-10.0.22621-SP0 |
| pandas | 3.1.0 |
| numpy | 2.5.3 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| implicit | 0.7.3 |
| lightgbm | 4.7.0 |
| SQLAlchemy | 2.1.9 |
| streamlit | 1.67.0 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| PyYAML | 6.0.3 |
| pyarrow | 26.0.1 |
| pytest | 9.1.1 |
| joblib | 1.6.0 |
| tqdm | 4.70.1 |

## 2. 数据文件与行数

| 文件 | 解析行数 | 格式异常行 | 大小 |
|---|---|---|---|
| ratings.dat | 1,000,209 | 0 | 23.45 MB |
| movies.dat | 3,883 | 0 | 167.3 KB |
| users.dat | 6,040 | 0 | 131.2 KB |

- 三个文件均使用 `::` 分隔、`latin-1` 编码读取。
- 解析前行级校验：字段数不符或空行计为异常；本次三个文件均为 0 条异常。
- 读取后再次核对行数与配置中的期望行数，不一致会直接抛错，避免静默丢行。

## 3. 数据质量检查

质量检查共 18 项：✅ 15 · ⚠️ 1 · ❌ 0 · ℹ️ 2。
状态为 `fail` 的检查会中止后续流程；`warn` 仅记录，不修改数据。

| 检查项 | 状态 | 级别 | 详情 |
|---|---|---|---|
| dat_line_format | ✅ pass | error | malformed lines: {'ratings': 0, 'movies': 0, 'users': 0} |
| expected_row_counts | ✅ pass | error | actual={'ratings': 1000209, 'movies': 3883, 'users': 6040}, expected={'ratings': 1000209, 'movies': 3883, 'users': 6040} |
| missing_values | ✅ pass | error | null cells: {'ratings': 0, 'movies': 0, 'users': 0} |
| duplicate_user_movie_pairs | ✅ pass | error | duplicated (user_id, movie_id) pairs: 0 |
| duplicate_entity_ids | ✅ pass | error | duplicated ids: {'movies': 0, 'users': 0} |
| referential_integrity | ✅ pass | error | rating user ids not in users.dat: 0; rating movie ids not in movies.dat: 0 |
| rating_range | ✅ pass | error | observed [1, 5], expected [1, 5] |
| timestamp_validity | ✅ pass | error | range: 2000-04-25 23:05:32 -> 2003-02-28 17:49:50 |
| user_activity_floor | ✅ pass | warning | min interactions per user=20, configured floor=5 |
| users_with_ratings | ✅ pass | warning | users with no ratings: 0 |
| genre_vocabulary | ✅ pass | error | genres observed=18, unexpected=[] |
| release_year_parsed | ✅ pass | warning | movies without a parsed year: 0 |
| gender_values | ✅ pass | error | unexpected gender values: [] |
| age_codes | ✅ pass | error | unexpected age codes: [] |
| occupation_codes | ✅ pass | error | unexpected occupation codes: [] |
| zip_format | ⚠️ warn | warning | non-5-digit zip codes retained (not dropped): 81 |
| unrated_catalog_movies | ℹ️ info | info | catalog movies with zero ratings: 177 |
| positive_label_rule | ℹ️ info | info | positive feedback = rating >= 4; share=0.5752 (575281/1000209) |

## 4. 数据概览

| 指标 | 数值 |
|---|---:|
| 评分数 | 1,000,209 |
| 用户数 | 6,040 |
| 电影目录数 | 3,883 |
| 有评分电影数 | 3,706 |
| 无评分电影数 | 177 |
| 用户-电影矩阵密度 | 4.26% |
| 用户-电影矩阵稀疏度 | 95.74% |
| 平均评分 | 3.5816 |
| 评分标准差 | 1.1171 |
| 评分 ≥ 4 占比 | 57.52%（575,281 条） |
| 时间范围 | 2000-04-25 23:05:32 至 2003-02-28 17:49:50 |
| 时间跨度 | 1,038 天（35 个月） |

## 5. 关键分布

### 5.1 用户活跃度（评分条数）

| 指标 | 数值 |
|---|---:|
| 最少 | 20 |
| P25 | 44 |
| 中位数 | 96 |
| 均值 | 165.6 |
| P75 | 208 |
| P90 | 400 |
| 最多 | 2314 |

所有用户至少有 20 条评分。Batch 1 的数据质量下限为
`data.min_user_interactions=5`；Batch 2 时间切分采用更严格的
`split.min_user_interactions=20`，两者都不会删除任何用户。
切分代码仍会对低于阈值的用户显式报错，而不是静默丢弃。

### 5.2 电影热度（评分数）

| 指标 | 数值 |
|---|---:|
| 最少 | 1 |
| 中位数 | 124 |
| 均值 | 269.9 |
| P90 | 730 |
| 最多 | 3428 |
| 平均评分的电影间中位数 | 3.33 |

热门电影与长尾电影数量差异显著；Popular 召回应被视为强基线，后续需用覆盖率指标约束热门偏置。

### 5.3 类型 Top 5（按评分数）

| 类型 | 评分数 | 目录电影数 | 平均评分 | 正反馈占比 |
|---|---|---|---|---|
| Comedy | 356,580 | 1,200 | 3.52 | 55.2% |
| Drama | 354,529 | 1,603 | 3.77 | 64.4% |
| Action | 257,457 | 503 | 3.49 | 53.9% |
| Thriller | 189,680 | 492 | 3.57 | 57.0% |
| Sci-Fi | 157,294 | 276 | 3.47 | 52.9% |

### 5.4 用户人口统计

| 性别 | 用户数 | 占比 |
|---|---|---|
| M | 4,331 | 71.7% |
| F | 1,709 | 28.3% |

| 年龄 | 用户数 | 占比 |
|---|---|---|
| Under 18 | 222 | 3.7% |
| 18-24 | 1,103 | 18.3% |
| 25-34 | 2,096 | 34.7% |
| 35-44 | 1,193 | 19.8% |
| 45-49 | 550 | 9.1% |
| 50-55 | 496 | 8.2% |
| 56+ | 380 | 6.3% |

| 职业（Top 5） | 用户数 | 占比 |
|---|---|---|
| college/grad student | 759 | 12.6% |
| other/not specified | 711 | 11.8% |
| executive/managerial | 679 | 11.2% |
| academic/educator | 528 | 8.7% |
| technician/engineer | 502 | 8.3% |

## 6. 数据统计图

### fig01_rating_distribution
![fig01_rating_distribution](figures/fig01_rating_distribution.png)

### fig02_monthly_activity
![fig02_monthly_activity](figures/fig02_monthly_activity.png)

### fig03_user_activity
![fig03_user_activity](figures/fig03_user_activity.png)

### fig04_movie_popularity
![fig04_movie_popularity](figures/fig04_movie_popularity.png)

### fig05_genre_distribution
![fig05_genre_distribution](figures/fig05_genre_distribution.png)

### fig06_genre_mean_rating
![fig06_genre_mean_rating](figures/fig06_genre_mean_rating.png)

### fig07_user_demographics
![fig07_user_demographics](figures/fig07_user_demographics.png)


## 7. 结论与 Batch 2 注意事项

1. **数据完整性良好**：无缺失、无重复用户-电影对、无孤儿 ID、评分全部在 1–5 范围内；无需删除任何评分记录。
2. **时间切分前提**：`ratings.dat` 的行顺序不等于用户内部时间顺序。Batch 2 必须按 `(user_id, timestamp)` 排序，并为同一时间戳定义确定性二级排序键（`movie_id`），再执行 80%/10%/10% 切分。
3. **正反馈规则**：评分 ≥ 4 为正反馈，共 575,281 条（57.52%）。Batch 2 将同时保留显式评分矩阵与二值正反馈矩阵，所有后续召回/排序实验必须明确使用哪一种。
4. **短序列策略**：本数据集所有用户 ≥ 20 条交互，`min_user_interactions=5` 不会过滤用户；若未来数据出现不足阈值用户，策略为“过滤并记录过滤前后用户数与交互数”，而不是静默丢弃。
5. **无评分电影**：177 部目录电影没有任何评分。它们不能进入协同过滤矩阵，也不能作为验证/测试目标；Batch 6 的基于类型的新电影冷启动推荐可以使用其元数据。
6. **zip 异常值**：non-5-digit zip codes retained (not dropped): 81。这些用户保留，派生 `zip5`/`zip_prefix3`；核心推荐模型不依赖邮编，ZIP+4 不应被当作无效用户剔除。
7. **防泄漏**：本批次尚未切分数据；Batch 2 起，用户统计、物品统计与协同过滤矩阵只能使用训练时间截点之前的数据，测试集仅用于最终评估。

## 8. 复现方式

```bash
python scripts/run_batch1_data.py
python -m pytest tests/ -q
```

输出产物：

| 产物 | 路径 |
|---|---|
| 清洗后评分表 | data/processed/ratings.parquet |
| 清洗后电影表 | data/processed/movies.parquet |
| 清洗后用户表 | data/processed/users.parquet |
| 质量检查 + 统计 JSON | reports/experiment_results/batch1_data_quality.json |
| rating_distribution | reports/experiment_results/batch1_rating_distribution.csv |
| user_activity_bins | reports/experiment_results/batch1_user_activity_bins.csv |
| movie_popularity_bins | reports/experiment_results/batch1_movie_popularity_bins.csv |
| genre_stats | reports/experiment_results/batch1_genre_stats.csv |
| monthly_activity | reports/experiment_results/batch1_monthly_activity.csv |
| gender_distribution | reports/experiment_results/batch1_gender_distribution.csv |
| age_distribution | reports/experiment_results/batch1_age_distribution.csv |
| occupation_distribution | reports/experiment_results/batch1_occupation_distribution.csv |
| top_popular_movies | reports/experiment_results/batch1_top_popular_movies.csv |
| top_rated_movies | reports/experiment_results/batch1_top_rated_movies.csv |
