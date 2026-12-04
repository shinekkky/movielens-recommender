# Batch 4 ALS 与多路召回融合实验报告

- 生成时间：2026-12-03 17:31:56
- 实验 ID：`a40ad2adf9af4bedaf02131cbfcda3b6`
- 运行模式：full
- 数据集：MovieLens 1M（Batch 1 清洗，Batch 2 用户内时间切分）
- 训练输入：仅 `data/split/train_positive_matrix.npz`（rating >= 4）
- 评估数据：仅 Validation Positive；Test 全程封存
- 总耗时：35.72s

## 1. ALS 算法

使用 `implicit` 库的 CPU 隐式反馈 ALS（Collaborative Filtering for Implicit
Feedback Datasets）。Train Positive 二值矩阵乘以置信度系数 alpha 后作为置信矩阵，
交替最小二乘求解用户/物品因子。

| 参数 | 数值 |
|---|---:|
| factors | 64 |
| regularization | 0.05 |
| iterations | 15 |
| alpha | 40.0 |
| random_state | 42 |
| num_threads | 1 |
| model_version | implicit-als-0.7.3-cpu |

训练诊断：

| 指标 | 数值 |
|---|---:|
| 训练耗时 | 1183.1 ms |
| 峰值内存 | 11.60 MB |
| 用户因子形状 | [6040, 64] |
| 物品因子形状 | [3706, 64] |
| 因子无 NaN/Inf | True |
| 训练正反馈数 | 469,250 |

- 固定 random_state 并以单线程 BLAS（`threadpool_limits(1)`）训练，重复训练因子逐位一致。
- 零正反馈物品的 ALS 因子范数为 0（正则化收敛到零向量），相似度查询不会为其伪造分数。
- 推荐分数 = 用户因子 · 物品因子，可正可负；负分物品不进入候选。

## 2. 多路召回融合

| 参数 | 数值 |
|---|---:|
| 来源 | popular, item_cf, user_cf, als |
| 每路候选数 | 100 |
| Weighted 权重 | {'popular': 0.1, 'item_cf': 0.35, 'user_cf': 0.25, 'als': 0.3} |
| RRF 常数 c | 60.0 |

- **Weighted Score Fusion**：每路分数先在该路候选内做 min-max 归一化到 [0,1]
  （消除 Popular 计数、CF 相似度、ALS 点积之间的量纲差异；并列时统一取 0.5），
  再按权重加权求和；某路缺失时该路贡献为 0。
- **RRF**：`score(item) = Σ 1/(c + rank(item, source))`，c = 60.0。
- 去重：同一电影只保留一条，记录各路 rank 与原始分数。
- 已看过滤：各来源已排除 Train 全交互电影，融合结果再次校验。
- 权重仅由配置给定，未使用 Test 指标挑选；Validation 只用于本轮比较并全部记录。

## 3. 评估设置

| 指标 | 定义 |
|---|---|
| Recall@K | \|rec@K ∩ rel\| / \|rel\|，rel 为用户 Validation Positive |
| Precision@K | \|rec@K ∩ rel\| / K（分母固定为 K） |
| NDCG@K | 二值相关 DCG / IDCG，IDCG 长度 = min(\|rel\|, K) |
| HitRate@K | top-K 内存在相关物品记 1 |
| Coverage@K | 评估用户 distinct 推荐物品数 / 候选全集 |

- 评估用户集合：Validation 中至少 1 条映射内正反馈的用户。
- 候选全集：train_positive_items（有至少 1 条 Train 正反馈的电影（四路召回均可能产出）,
  共 3465 部）。Train 中有交互但无正反馈的电影
  （241 部）无法被基于 Train Positive 的召回产出，不计入分母；
  这一选择使覆盖率衡量"可推荐空间"的真实使用率。
- 重复推荐物品在指标计算前去重（保留最优排名）；推荐数量不足 K 时按实际列表长度计算。

用户统计：

| 项目 | 数值 |
|---|---|
| Validation 总用户数 | 6040 |
| Validation 记录数 | 99692 |
| Validation 正反馈记录数 | 53006 |
| 有 Validation 正反馈的用户数 | 5789 |
| 映射外的相关记录数 | 0 |
| 落在 Train 无正反馈电影上的相关记录数（召回盲区） | 30 |
| 可评估用户数（≥1 条映射内 Validation 正反馈） | 5789 |
| 被排除用户数 | 251 |
| 排除原因 | no_mapped_validation_positives |
| 实际参与评估用户数 | 5789 |

Validation 正反馈全部落在映射内的电影上（映射外 0 条）；其中 30 条落在 Train 无正反馈的电影上，这些是任何 Train Positive 召回算法
  都无法命中的盲区，会如实拉低 Recall 上限。

## 4. 六种算法的指标对比

| 算法 | K | Recall | Precision | NDCG | HitRate | Coverage | Distinct@K | 全集 |
|---|---|---|---|---|---|---|---|---|
| popular | 10 | 0.0493 | 0.0447 | 0.0585 | 0.2589 | 0.0358 | 124 | 3465 |
| popular | 20 | 0.0942 | 0.0397 | 0.0707 | 0.3883 | 0.0537 | 186 | 3465 |
| item_cf | 10 | 0.0812 | 0.0583 | 0.0832 | 0.3450 | 0.1316 | 456 | 3465 |
| item_cf | 20 | 0.1345 | 0.0508 | 0.0987 | 0.4768 | 0.1824 | 632 | 3465 |
| user_cf | 10 | 0.0937 | 0.0620 | 0.0891 | 0.3688 | 0.2055 | 712 | 3465 |
| user_cf | 20 | 0.1619 | 0.0537 | 0.1089 | 0.5165 | 0.2771 | 960 | 3465 |
| als | 10 | 0.0472 | 0.0210 | 0.0339 | 0.1828 | 0.6176 | 2140 | 3465 |
| als | 20 | 0.0871 | 0.0212 | 0.0484 | 0.3237 | 0.6733 | 2333 | 3465 |
| weighted_fusion | 10 | 0.0855 | 0.0599 | 0.0871 | 0.3534 | 0.2964 | 1027 | 3465 |
| weighted_fusion | 20 | 0.1388 | 0.0499 | 0.1017 | 0.4918 | 0.4929 | 1708 | 3465 |
| rrf_fusion | 10 | 0.0792 | 0.0583 | 0.0816 | 0.3444 | 0.0926 | 321 | 3465 |
| rrf_fusion | 20 | 0.1295 | 0.0498 | 0.0957 | 0.4783 | 0.1717 | 595 | 3465 |

## 5. 用户分层结果

分层仅使用 Train 正反馈历史长度，边界为 [10, 50]，
标签 ['short', 'medium', 'long']（<10 短历史，[10,50) 中等，>=50 长历史）。

| 算法 | 分层 | K | 用户数 | Recall | Precision | NDCG | HitRate |
|---|---|---|---|---|---|---|---|
| popular | long | 10 | 2879 | 0.0448 | 0.0708 | 0.0782 | 0.3776 |
| popular | medium | 10 | 2767 | 0.0536 | 0.0193 | 0.0390 | 0.1442 |
| popular | short | 10 | 143 | 0.0536 | 0.0091 | 0.0375 | 0.0909 |
| popular | long | 20 | 2879 | 0.0790 | 0.0613 | 0.0833 | 0.5175 |
| popular | medium | 20 | 2767 | 0.1080 | 0.0187 | 0.0582 | 0.2642 |
| popular | short | 20 | 143 | 0.1311 | 0.0101 | 0.0584 | 0.1888 |
| item_cf | long | 10 | 2879 | 0.0549 | 0.0831 | 0.0919 | 0.4373 |
| item_cf | medium | 10 | 2767 | 0.1052 | 0.0344 | 0.0741 | 0.2566 |
| item_cf | short | 10 | 143 | 0.1445 | 0.0231 | 0.0830 | 0.1958 |
| item_cf | long | 20 | 2879 | 0.0987 | 0.0745 | 0.1007 | 0.5891 |
| item_cf | medium | 20 | 2767 | 0.1662 | 0.0278 | 0.0961 | 0.3683 |
| item_cf | short | 20 | 143 | 0.2409 | 0.0189 | 0.1098 | 0.3147 |
| user_cf | long | 10 | 2879 | 0.0570 | 0.0849 | 0.0942 | 0.4408 |
| user_cf | medium | 10 | 2767 | 0.1256 | 0.0396 | 0.0824 | 0.2978 |
| user_cf | short | 10 | 143 | 0.2156 | 0.0322 | 0.1151 | 0.2937 |
| user_cf | long | 20 | 2879 | 0.1013 | 0.0741 | 0.1020 | 0.5870 |
| user_cf | medium | 20 | 2767 | 0.2147 | 0.0340 | 0.1137 | 0.4474 |
| user_cf | short | 20 | 143 | 0.3601 | 0.0269 | 0.1551 | 0.4336 |
| als | long | 10 | 2879 | 0.0180 | 0.0209 | 0.0223 | 0.1820 |
| als | medium | 10 | 2767 | 0.0741 | 0.0212 | 0.0448 | 0.1847 |
| als | short | 10 | 143 | 0.1166 | 0.0161 | 0.0583 | 0.1608 |
| als | long | 20 | 2879 | 0.0394 | 0.0228 | 0.0310 | 0.3373 |
| als | medium | 20 | 2767 | 0.1322 | 0.0199 | 0.0653 | 0.3133 |
| als | short | 20 | 143 | 0.1725 | 0.0129 | 0.0746 | 0.2517 |
| weighted_fusion | long | 10 | 2879 | 0.0567 | 0.0843 | 0.0942 | 0.4404 |
| weighted_fusion | medium | 10 | 2767 | 0.1112 | 0.0362 | 0.0792 | 0.2689 |
| weighted_fusion | short | 10 | 143 | 0.1667 | 0.0252 | 0.0942 | 0.2378 |
| weighted_fusion | long | 20 | 2879 | 0.0972 | 0.0714 | 0.0999 | 0.5929 |
| weighted_fusion | medium | 20 | 2767 | 0.1779 | 0.0293 | 0.1032 | 0.3968 |
| weighted_fusion | short | 20 | 143 | 0.2203 | 0.0171 | 0.1099 | 0.2937 |
| rrf_fusion | long | 10 | 2879 | 0.0557 | 0.0847 | 0.0927 | 0.4432 |
| rrf_fusion | medium | 10 | 2767 | 0.0992 | 0.0326 | 0.0696 | 0.2483 |
| rrf_fusion | short | 10 | 143 | 0.1643 | 0.0231 | 0.0915 | 0.2168 |
| rrf_fusion | long | 20 | 2879 | 0.0968 | 0.0736 | 0.0995 | 0.5891 |
| rrf_fusion | medium | 20 | 2767 | 0.1588 | 0.0267 | 0.0912 | 0.3722 |
| rrf_fusion | short | 20 | 143 | 0.2197 | 0.0168 | 0.1081 | 0.3007 |

## 6. 性能与内存

| 阶段 | 耗时 ms | 峰值 MB |
|---|---|---|
| setup | 151.8 | - |
| model_fit | 1183.4 | 11.60 |
| recall | 34306.2 | - |
| evaluation | 3.3 | - |

| 算法 | 构建/训练 ms | 评估 ms | 候选数均值 | 评估用户数 |
|---|---|---|---|---|
| popular | - | 437.0 | - | 5789 |
| item_cf | - | 509.2 | - | 5789 |
| user_cf | - | 515.0 | - | 5789 |
| als | - | 499.2 | - | 5789 |
| weighted_fusion | - | 4168.6 | - | 5789 |
| rrf_fusion | - | 3411.5 | - | 5789 |

## 7. 数据泄漏检查

- ALS 训练矩阵仅来自 `train_positive_matrix.npz`；Validation/Test 不参与训练。
- Popular 统计、ItemCF/UserCF 相似度、用户历史与已看过滤仅来自 Train。
- Test Positive 在脚本中不被加载。
- 修改 Validation/Test 副本不影响模型结果的回归测试位于
  `tests/test_recall_boundaries.py`、`tests/test_als.py`、`tests/test_evaluation.py`。
- 融合权重来自配置文件，未依据 Test 或 Validation 指标挑选。

## 8. 结论与已知限制

- 指标均由真实推荐结果计算；若 ALS 或融合低于单路算法，报告如实呈现，不做挑选性展示。
- 本轮默认 ALS 参数（factors=64, iterations=15, alpha=40, reg=0.05）下 Recall 低于
  UserCF/ItemCF，但 Coverage 远高于它们（@10 为 0.618 vs 0.206）；融合提升覆盖率且
  Recall 接近最优单路。参数调优属于后续 Validation 实验范畴，本轮不做 Test 调参。
- Validation 正反馈中有 30 条落在 Train 无正反馈的电影上，这些物品任何 Train Positive 召回算法
  都无法命中，是 Recall 的天然上限因素之一。
- ALS 因子是稠密学习向量：它可能为 Train 无交互物品给出正分，这是模型泛化行为，
  与协同过滤"无相似度"不同；覆盖率分析需注意这一差异。
- 本阶段未实现排序模型、MMR、复杂冷启动策略、Test 调参与前端。
- 与 Batch 3 相比：新增 ALS、两种融合策略、Validation 离线评测与实验记录；
  Popular/ItemCF/UserCF 的训练口径与 Batch 3 完全一致，未改变。

## 9. 复现

```bash
python scripts/run_batch4_als_fusion.py            # 完整实验
python scripts/run_batch4_als_fusion.py --quick    # 快速抽样模式
python -m pytest -q
```

随机种子：42。
