# Batch 3 召回算法报告

- 生成时间：2026-12-03 17:27:36
- 数据集：MovieLens 1M，Batch 1 清洗、Batch 2 用户内时间切分
- 训练输入：`data/split/train_positive_matrix.npz` 与 `data/split/train_interaction_matrix.npz`
- 用户历史：仅 Train
- Validation/Test：不参与 Popular 统计、相似度计算、用户历史或候选构建
- 请求用户数：20
- 每个用户 Top-K：10
- 完整运行耗时：1.16s（不含 pytest）

## 1. 数据边界

| 指标 | 数值 |
|---|---:|
| 用户数 | 6,040 |
| 有评分电影映射 | 3,706 |
| Train 全交互 | 797,758 |
| Train 正反馈交互 | 469,250 |
| Train 有交互电影 | 3,667 |
| Train 无交互电影（有评分但仅 Validation/Test） | 39 |
| Train 有正反馈电影（CF 可支持） | 3,465 |
| Train 无正反馈电影（CF 不可支持） | 241 |
| 目录电影（Batch 1） | 3,883 |
| 用户历史行数 | 797,758 |

- Popular、ItemCF、UserCF 均只读取 Train 矩阵。
- 用户已看过滤使用 Train 全交互矩阵，不使用 Validation/Test。
- 冷启动电影保留在电影映射中，但 Train 无正反馈时相似度为 0，不伪造分数。
- 同一 timestamp 的跨集合 tie 不作为严格时间先后；本阶段没有构建时间感知评估历史。

## 2. 算法定义

### Popular

- 分数为 Train Positive 中对该电影产生正反馈的**唯一用户数**。
- `positive_interactions` 同时记录；由于 Batch 2 矩阵是二值矩阵，两者在数值上相同。
- 排序：分数降序，原始 `movie_id` 升序。
- 只统计 Train；Validation/Test-only 电影热度为 0。
- 对每个用户过滤 Train 已交互电影。

### ItemCF

- Train Positive 二值矩阵 `X`，物品共现 `C = X.T @ X`。
- 最小共现过滤：`C_ij >= 2`。
- Cosine 相似度：`sim(i,j) = C_ij / sqrt(n_i * n_j)`；零范数物品保持零相似度。
- 相似度显式对称化，对角线清零。
- 相似度阈值：`0.0`。
- 每个物品保留 Top-50 个邻居。
- 推荐分数：`score(u, i) = Σ_{j ∈ history(u)} sim(j, i)`。
- 只对用户 Train 正反馈历史累加；已看过滤使用 Train 全交互。
- 单电影相似物品查询：`ItemCFRecommender.similar_items(movie_id, top_k)`。

### UserCF

- 用户向量 L2 归一化，按需计算 `sim(u, v) = x_u · x_v / (||x_u|| ||x_v||)`。
- 不创建 6,040 × 6,040 dense 用户相似度矩阵；使用稀疏矩阵-向量乘法。
- 排除自身邻居，按相似度降序、用户 ID 升序取 Top-50。
- 推荐分数：`score(u, i) = Σ_{v ∈ neighbors(u)} sim(u, v) * 1[v interacted i in Train Positive]`。
- 邻居列表按用户/邻居数缓存，重复请求结果一致。
- 已看过滤使用 Train 全交互。

## 3. 实际召回结果

| 算法 | 请求用户 | 有结果 | 覆盖率 | 推荐数 | 平均候选数 | 平均邻居数 | 平均 ms | P95 ms | 构建 ms | 峰值 MB | 模型 NNZ | 模型 MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| popular | 20 | 20 | 100.00% | 200 | 3350.10 | 0.00 | 0.125 | 0.155 | 0.27 | 0.18 | 3,465 | 0.00 |
| item_cf | 20 | 20 | 100.00% | 200 | 555.60 | 3482.50 | 0.165 | 0.291 | 885.58 | 200.59 | 161,619 | 1.25 |
| user_cf | 20 | 20 | 100.00% | 200 | 903.30 | 50.00 | 2.004 | 2.687 | 6.44 | 18.02 | 469,250 | 3.60 |

请求原因分布：

| 算法 | 原因 | 次数 |
|---|---|---|
| item_cf | ok | 20 |
| popular | ok | 20 |
| user_cf | ok | 20 |

## 4. 样例推荐

| 算法 | 用户 | 电影 | 标题 | 分数 | 排名 | 请求 ms | 候选数 | 邻居数 |
|---|---|---|---|---|---|---|---|---|
| popular | 1 | 2858 | American Beauty (1999) | 2627.000000 | 1 | 0.058 | 3423 | 0 |
| popular | 1 | 1196 | Star Wars: Episode V - The Empire Strikes Back (1980) | 2303.000000 | 2 | 0.058 | 3423 | 0 |
| popular | 1 | 1198 | Raiders of the Lost Ark (1981) | 2055.000000 | 3 | 0.058 | 3423 | 0 |
| popular | 1 | 593 | Silence of the Lambs, The (1991) | 2003.000000 | 4 | 0.058 | 3423 | 0 |
| popular | 1 | 1210 | Star Wars: Episode VI - Return of the Jedi (1983) | 1960.000000 | 5 | 0.058 | 3423 | 0 |
| popular | 1 | 2571 | Matrix, The (1999) | 1959.000000 | 6 | 0.058 | 3423 | 0 |
| popular | 1 | 589 | Terminator 2: Judgment Day (1991) | 1872.000000 | 7 | 0.058 | 3423 | 0 |
| popular | 1 | 318 | Shawshank Redemption, The (1994) | 1816.000000 | 8 | 0.058 | 3423 | 0 |
| popular | 1 | 858 | Godfather, The (1972) | 1804.000000 | 9 | 0.058 | 3423 | 0 |
| popular | 1 | 110 | Braveheart (1995) | 1788.000000 | 10 | 0.058 | 3423 | 0 |
| popular | 318 | 2858 | American Beauty (1999) | 2627.000000 | 1 | 0.032 | 3449 | 0 |
| popular | 318 | 260 | Star Wars: Episode IV - A New Hope (1977) | 2384.000000 | 2 | 0.032 | 3449 | 0 |
| popular | 318 | 1196 | Star Wars: Episode V - The Empire Strikes Back (1980) | 2303.000000 | 3 | 0.032 | 3449 | 0 |
| popular | 318 | 2028 | Saving Private Ryan (1998) | 2064.000000 | 4 | 0.032 | 3449 | 0 |
| popular | 318 | 1198 | Raiders of the Lost Ark (1981) | 2055.000000 | 5 | 0.032 | 3449 | 0 |
| popular | 318 | 593 | Silence of the Lambs, The (1991) | 2003.000000 | 6 | 0.032 | 3449 | 0 |
| popular | 318 | 1210 | Star Wars: Episode VI - Return of the Jedi (1983) | 1960.000000 | 7 | 0.032 | 3449 | 0 |
| popular | 318 | 2571 | Matrix, The (1999) | 1959.000000 | 8 | 0.032 | 3449 | 0 |
| popular | 318 | 589 | Terminator 2: Judgment Day (1991) | 1872.000000 | 9 | 0.032 | 3449 | 0 |
| popular | 318 | 527 | Schindler's List (1993) | 1852.000000 | 10 | 0.032 | 3449 | 0 |
| popular | 636 | 2858 | American Beauty (1999) | 2627.000000 | 1 | 0.029 | 3397 | 0 |
| popular | 636 | 2028 | Saving Private Ryan (1998) | 2064.000000 | 2 | 0.029 | 3397 | 0 |
| popular | 636 | 1198 | Raiders of the Lost Ark (1981) | 2055.000000 | 3 | 0.029 | 3397 | 0 |
| popular | 636 | 593 | Silence of the Lambs, The (1991) | 2003.000000 | 4 | 0.029 | 3397 | 0 |
| popular | 636 | 527 | Schindler's List (1993) | 1852.000000 | 5 | 0.029 | 3397 | 0 |
| popular | 636 | 608 | Fargo (1996) | 1843.000000 | 6 | 0.029 | 3397 | 0 |
| popular | 636 | 318 | Shawshank Redemption, The (1994) | 1816.000000 | 7 | 0.029 | 3397 | 0 |
| popular | 636 | 858 | Godfather, The (1972) | 1804.000000 | 8 | 0.029 | 3397 | 0 |
| popular | 636 | 2762 | Sixth Sense, The (1999) | 1742.000000 | 9 | 0.029 | 3397 | 0 |
| popular | 636 | 1270 | Back to the Future (1985) | 1712.000000 | 10 | 0.029 | 3397 | 0 |

## 5. 稀疏与内存情况

| 指标 | 数值 |
|---|---:|
| ItemCF 共现 NNZ（过滤前） | 6,676,709 |
| ItemCF 完整相似度 NNZ（Top-K 前） | 4,778,502 |
| ItemCF Top-K 相似度 NNZ | 161,619 |
| ItemCF Top-K 内存 | 1.25 MB |
| ItemCF 对称性最大误差 | 0.000e+00 |
| UserCF 归一化用户矩阵 NNZ | 469,250 |
| UserCF 归一化矩阵内存 | 3.60 MB |
| UserCF 是否创建 dense 用户相似矩阵 | False |

ItemCF/UserCF 的核心计算均使用 SciPy 稀疏矩阵；没有把完整用户/物品相似度矩阵转为 dense。
UserCF 不构建完整 User×User 相似度矩阵，而是对请求用户按需计算稀疏相似度行。

ItemCF 在截断前对完整 Cosine 相似度显式对称化，对角线清理；截断后的邻居列表是
按物品方向保存的 Top-K，不保证每条邻居关系都反向出现。`similar_items()` 按当前
物品的 Top-K 方向返回。

## 6. 冷启动与边界行为

- Train 无正反馈电影：241 部；它们不产生 Popular 热度或协同过滤相似度。
- 未知用户、无 Train 历史、无正反馈、无相似邻居、无候选等情况返回空结果，并在请求原因中记录。
- 不实现复杂冷启动策略、Popular fallback、ALS、多路融合、排序、MMR 或前端。
- 本阶段尚未计算 Recall/NDCG 等离线指标；这些属于后续评估阶段。

## 7. 测试

测试覆盖统一接口、Popular 热度与并列、ItemCF 手算与 dense 参考、UserCF 手算、稀疏性、Top-K、缓存、数据泄漏、冷启动、重复运行和真实数据召回。具体 pytest 输出见 Batch 3 验收报告。

## 8. 复现

```bash
python scripts/run_batch3_recall.py
python -m pytest -q
```

随机种子：42。用户抽样为确定性等间隔抽样，不使用随机召回切分。
