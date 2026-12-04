# Batch 5 特征工程与排序实验报告

- 生成时间：2026-12-03 21:03:49
- 实验 ID：`915aec5ec14d4ede8e9bffd75f864e4f`
- 数据集：MovieLens 1M（Batch 1 清洗、Batch 2 用户内时间切分）
- 训练边界：Batch 2 的 **Train** 内全局滚动窗口；Test 全程封存
- 特征版本：`batch5-v1`
- 随机种子：42
- 总耗时：229.61s

## 1. 完成内容

本阶段实现：全局滚动时间窗口、内部召回候选生成、用户/物品/交互/召回特征、候选内负采样、Logistic Regression 与 LightGBM 排序器、统一排序服务、复用 Batch 4 指标的离线评测、完整候选统计与实验记录。

## 2. 全局时间边界与防泄漏

这不是逐用户切分：每个窗口的 cutoff 是全局时间点，所有用户的 history 都严格满足
`timestamp < cutoff`，标签只来自 `[cutoff, cutoff + 90d)`
且仍在 Train 内。因此用户 A 的特征/召回模型不会使用任何晚于其预测截止点的用户 B 行为。

| 窗口 | cutoff (unix) | label_end (unix) | history 行 | label 行 | 可训练用户 | 排除用户 | 排除原因 |
|---|---|---|---|---|---|---|---|
| global_q0.10 | 965644159 | 973420159 | 248248 | 177773 | 165 | 1898 | {'insufficient_label_positives': 1866, 'insufficient_history': 32} |
| global_q0.20 | 974584385 | 982360385 | 465084 | 300587 | 192 | 3585 | {'insufficient_label_positives': 3546, 'insufficient_history': 39} |
| global_q0.30 | 983524612 | 991300612 | 767853 | 8471 | 203 | 5832 | {'insufficient_label_positives': 5797, 'insufficient_history': 35} |
| global_q0.40 | 992464838 | 1000240838 | 777542 | 6709 | 155 | 5881 | {'insufficient_label_positives': 5852, 'insufficient_history': 29} |
| global_q0.50 | 1001405065 | 1009181065 | 784979 | 3292 | 91 | 5946 | {'insufficient_label_positives': 5921, 'insufficient_history': 25} |
| global_q0.60 | 1010345292 | 1018121292 | 788943 | 3393 | 60 | 5978 | {'insufficient_label_positives': 5963, 'insufficient_history': 15} |
| global_q0.70 | 1019285518 | 1027061518 | 792641 | 1748 | 51 | 5988 | {'insufficient_label_positives': 5982, 'insufficient_history': 6} |
| global_q0.80 | 1028225745 | 1036001745 | 794497 | 1281 | 23 | 6016 | {'insufficient_label_positives': 6011, 'insufficient_history': 5} |

- 所有候选在 window.history 快照上生成；特征统计只从该快照计算。
- 标签只从 label_window 的 rating>=4 构造；label_window 的行不进入特征或召回。
- Validation 仅在完整 Train 召回后用于评估；Test 未被加载。
- 候选内负样本是“未观测候选”，不是用户明确不喜欢；负采样比例
  3.0。
- 代码边界：`src/ranking/dataset.py`、`src/ranking/features.py`、
  `src/ranking/train_data.py`；测试 `tests/test_ranking_leakage.py`。

## 3. 训练数据与正负样本

- 训练窗口数：8
- 训练样本数：40,567
- 正样本数：10,813
- 负样本数：29,754
- 正样本比例：26.65%
- 用户组数：539

窗口级候选/采样统计：

| 窗口 | 候选数 | 去重前 | 正候选 | 负候选 | 采样后 | 无正候选用户 |
|---|---|---|---|---|---|---|
| global_q0.10 | 33537 | 66000 | 2690 | 30847 | 9002 | 15 |
| global_q0.20 | 39490 | 76800 | 2405 | 37085 | 9155 | 24 |
| global_q0.30 | 44073 | 81200 | 2036 | 42037 | 7871 | 19 |
| global_q0.40 | 33053 | 62000 | 1607 | 31446 | 6254 | 14 |
| global_q0.50 | 20144 | 36400 | 727 | 19417 | 2901 | 8 |
| global_q0.60 | 13051 | 24000 | 666 | 12385 | 2656 | 1 |
| global_q0.70 | 10838 | 20400 | 416 | 10422 | 1664 | 3 |
| global_q0.80 | 4817 | 9200 | 266 | 4551 | 1064 | 1 |

## 4. 特征清单与统计

共 34 个特征，固定顺序，版本 `batch5-v1`。

| 特征 | 缺失率 | 均值 | 标准差 | 最小 | 最大 |
|---|---|---|---|---|---|
| user_history_count | 0.0000 | 206.8972 | 209.8205 | 10.0000 | 1440.0000 |
| user_positive_count | 0.0000 | 131.1879 | 139.5312 | 3.0000 | 1063.0000 |
| user_positive_ratio | 0.0000 | 0.6563 | 0.1526 | 0.1304 | 1.0000 |
| user_avg_rating | 0.0000 | 3.7878 | 0.3759 | 2.4888 | 4.9286 |
| user_history_recency_days | 0.0000 | 87.9960 | 133.3187 | 0.0001 | 695.1261 |
| user_activity_level | 0.0000 | 1.7888 | 0.4082 | 1.0000 | 2.0000 |
| item_history_count | 0.0000 | 686.3722 | 500.8626 | 3.0000 | 3142.0000 |
| item_positive_count | 0.0000 | 499.2314 | 404.7760 | 2.0000 | 2623.0000 |
| item_positive_ratio | 0.0000 | 0.6993 | 0.1342 | 0.0638 | 0.9655 |
| item_avg_rating | 0.0000 | 3.9053 | 0.3495 | 1.8000 | 5.0000 |
| item_popularity_rank | 0.0000 | 314.3179 | 383.7445 | 1.0000 | 3015.0000 |
| item_recent_popularity | 0.0000 | 46.0619 | 64.1051 | 0.0000 | 395.0000 |
| item_in_history | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| user_item_history_count | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| user_item_last_interaction_gap_days | 1.0000 | - | - | - | - |
| user_item_mean_rating | 1.0000 | - | - | - | - |
| user_item_seen_flag | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| recall_source_count | 0.0000 | 1.9647 | 1.0727 | 1.0000 | 4.0000 |
| popular_rank | 0.5083 | 48.9559 | 29.1476 | 1.0000 | 100.0000 |
| item_cf_rank | 0.5000 | 48.8331 | 29.2669 | 1.0000 | 100.0000 |
| user_cf_rank | 0.4987 | 48.7528 | 29.2272 | 1.0000 | 100.0000 |
| als_rank | 0.5283 | 50.2099 | 28.7579 | 1.0000 | 100.0000 |
| popular_score | 0.5083 | 750.4958 | 422.8464 | 131.0000 | 2623.0000 |
| item_cf_score | 0.5000 | 4.9469 | 4.4316 | 0.1627 | 51.8709 |
| user_cf_score | 0.4987 | 4.8753 | 2.9532 | 0.3707 | 19.1635 |
| als_score | 0.5283 | 1.0241 | 0.1057 | 0.4915 | 1.6758 |
| weighted_fusion_score | 0.0000 | 0.1144 | 0.1441 | 0.0000 | 1.0000 |
| weighted_fusion_rank | 0.0000 | 104.2596 | 64.4762 | 1.0000 | 284.0000 |
| rrf_fusion_score | 0.0000 | 0.0194 | 0.0135 | 0.0063 | 0.0656 |
| rrf_fusion_rank | 0.0000 | 103.7746 | 64.5160 | 1.0000 | 284.0000 |
| popular_present | 0.0000 | 0.4917 | 0.4999 | 0.0000 | 1.0000 |
| item_cf_present | 0.0000 | 0.5000 | 0.5000 | 0.0000 | 1.0000 |
| user_cf_present | 0.0000 | 0.5013 | 0.5000 | 0.0000 | 1.0000 |
| als_present | 0.0000 | 0.4717 | 0.4992 | 0.0000 | 1.0000 |

缺失处理：召回来源缺失保留 NaN 并同时输出 `*_present` 指示位；用户/物品/交互缺失按
schema 中的规则处理（0 或 NaN），树模型直接使用 NaN，LR 使用常数 0 缺失填补并附加
缺失指示列。特征矩阵不包含 label、user_id、movie_id 或未来字段。

## 5. 排序模型

| 模型 | 版本 | 特征版本 | 训练样本 | 正样本 | 负样本 | 训练 ms | 峰值 MB | 模型字节 |
|---|---|---|---|---|---|---|---|---|
| lr | lr-v1 | batch5-v1 | 40567 | 10813 | 29754 | 363.4 | 32.57 | 4705 |
| lightgbm | lightgbm-v1 | batch5-v1 | 40567 | 10813 | 29754 | 1213.1 | 11.23 | 693092 |

模型参数来自 `configs/ranking.yaml`；模型保存于 `artifacts/ranking/models/`。
LR 参数：`{'C': 1.0, 'class_weight': 'balanced', 'max_iter': 2000, 'solver': 'lbfgs', 'model_version': 'lr-v1'}`。
LightGBM 参数：`{'n_estimators': 200, 'learning_rate': 0.05, 'num_leaves': 31, 'max_depth': -1, 'min_child_samples': 20, 'subsample': 0.9, 'colsample_bytree': 0.9, 'reg_alpha': 0.0, 'reg_lambda': 1.0, 'model_version': 'lightgbm-v1'}`。
LR 使用类别权重和固定随机种子；LightGBM 使用固定随机种子和固定参数，
输出概率作为排序分数。保存/加载测试验证预测结果一致。

## 6. 排序前后指标对比

候选集合固定后，单路/融合基线与排序模型使用相同或各自的候选来源；Ranker 只在已有
候选集合内重排，不会扩大候选覆盖范围。候选池 Recall（所有召回来源并集）
= 0.5768。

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
| lr | 10 | 0.0870 | 0.0611 | 0.0884 | 0.3576 | 0.1206 | 418 | 3465 |
| lr | 20 | 0.1423 | 0.0526 | 0.1044 | 0.4928 | 0.1582 | 548 | 3465 |
| lightgbm | 10 | 0.0838 | 0.0602 | 0.0834 | 0.3619 | 0.1466 | 508 | 3465 |
| lightgbm | 20 | 0.1384 | 0.0515 | 0.0992 | 0.4944 | 0.2332 | 808 | 3465 |

## 7. 用户分层结果

分层仅使用 Train 正反馈历史长度（短/中/长），不使用 Validation/Test。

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
| lr | long | 10 | 2879 | 0.0571 | 0.0861 | 0.0956 | 0.4453 |
| lr | medium | 10 | 2767 | 0.1139 | 0.0370 | 0.0803 | 0.2725 |
| lr | short | 10 | 143 | 0.1702 | 0.0259 | 0.0981 | 0.2378 |
| lr | long | 20 | 2879 | 0.1003 | 0.0760 | 0.1036 | 0.5926 |
| lr | medium | 20 | 2767 | 0.1808 | 0.0300 | 0.1045 | 0.3979 |
| lr | short | 20 | 143 | 0.2432 | 0.0192 | 0.1193 | 0.3217 |
| lightgbm | long | 10 | 2879 | 0.0578 | 0.0858 | 0.0935 | 0.4571 |
| lightgbm | medium | 10 | 2767 | 0.1077 | 0.0354 | 0.0731 | 0.2707 |
| lightgbm | short | 10 | 143 | 0.1457 | 0.0231 | 0.0805 | 0.2098 |
| lightgbm | long | 20 | 2879 | 0.1003 | 0.0746 | 0.1011 | 0.5985 |
| lightgbm | medium | 20 | 2767 | 0.1726 | 0.0291 | 0.0967 | 0.3954 |
| lightgbm | short | 20 | 143 | 0.2424 | 0.0189 | 0.1080 | 0.3147 |

## 8. 候选集统计（完整评估用户）

| 项目 | 数值 |
|---|---|
| 用户数 | 5789 |
| 有候选用户数 | 5789 |
| 无候选用户数 | 0 |
| 唯一候选数 | 1185684 |
| 去重前候选数 | 2315600 |
| 去重移除数 | 1129916 |
| 每用户候选数均值 | 204.82 |
| 每用户候选数中位数 | 200.00 |
| 每用户候选数 P90 | 245.00 |
| 每用户候选数 P95 | 251.00 |
| 每用户候选数最小/最大 | 146.0 / 309.0 |
| 各召回源候选数 | {'popular': 578900, 'item_cf': 578900, 'user_cf': 578900, 'als': 578900} |
| 候选来源数量分布 | {1: 564734, 2: 259503, 3: 213928, 4: 147519} |
| 有 Validation 正反馈但候选集未命中的用户数 | 482 |
| 候选池 Recall（均值） | 0.5768 |

每用户候选统计保存在实验目录的 `candidate_user_stats.csv`，候选来源数量、去重前后
数量和来源贡献均来自实际评估用户，不是单用户探针。

Batch 4 的 `metrics.csv` 已经完整包含 @10/@20 的 Recall/Precision/NDCG/HitRate/
Coverage；Batch 4 的 candidate_count 只是探针用户值的问题，已由本阶段的完整
评估用户候选统计补齐，未修改 Batch 4 历史实验结果。

## 9. 性能

| 阶段 | 耗时 ms | 峰值 MB |
|---|---|---|
| load | 186.4 | - |
| windows | 1243.1 | - |
| training_data | 94661.9 | 241.14 |
| validation_candidates | 52698.4 | - |
| ranker_inference | 26700.1 | - |
| evaluation | 4237.9 | - |

模型训练/推理详情见 `performance.json` 和 `experiment.json`。

## 10. 数据泄漏检查结论

- 训练候选只由 window.history 快照的 Popular/ItemCF/UserCF/ALS 生成。
- 训练特征的用户、物品、交互统计只由 window.history 计算；label_window 不进入特征。
- 负样本只从候选集合中抽取，不使用全目录随机负样本。
- Validation 标签只用于评估；Test 不参与训练、特征、模型选择或调参。
- 对窗口边界有显式断言：history.max(timestamp) < cutoff，label_window 的 timestamp
  均落在 [cutoff, end)。
- 若排序模型效果不如 Weighted/UserCF，报告如实展示，不隐藏较差结果。

## 11. 已知限制

- 全局窗口取 Train 时间范围分位点；窗口数量、标签窗长度和最小历史数由配置决定。
- 全局窗口要求同一用户同时有 cutoff 前历史和 cutoff 后正反馈；最终只有 539 个
  用户被用于排序训练，其余用户在对应窗口以 `insufficient_history` 或
  `insufficient_label_positives` 明确排除。这是全局时间策略的真实代价，不能以
  Validation/Test 数据补齐。
- 候选集合来自 Batch 3/4 的四路召回；排序无法召回候选集合之外的物品，候选池
  Recall=0.5768 是排序后 Top-K 指标的上界参考；482 名有 Validation 正反馈的用户
  在候选池中没有命中正样本，也会限制 Recall。
- 候选由召回器过滤了 Train 已看电影，因此在当前训练数据中
  `user_item_history_count` 恒为 0，`user_item_last_interaction_gap_days` 和
  `user_item_mean_rating` 全部缺失；特征已实现，但在这类“只对未看候选排序”的任务中
  没有可用历史配对信号。
- LR 缺失填补可能弱于树模型原生 NaN 处理；LightGBM 在当前参数下未超过 LR，
  结果如实保留。
- 本阶段不实现 LightGBMRanker group-wise、多路融合调参、MMR、复杂冷启动或前端。
- 未使用 Test 数据进行模型选择或最终汇报。

## 12. 测试与验收结果

```text
完整 pytest:       370 passed in 33.72s
Batch 5 专项测试:  83 passed in 2.97s
Batch 1–4 测试:    287 passed（原有测试全部保留）
Ruff lint:         All checks passed
Ruff format:       88 files already formatted
pip check:         No broken requirements found
```

覆盖：

- 全局窗口边界：history.max(timestamp) < cutoff、label_window 只含 cutoff 后、
  跨用户未来事件不改变早期特征上下文。
- 特征 schema、固定顺序、缺失率、标签/ID 不进入特征、快照切点差异。
- 候选只来自召回候选、四路来源与融合分数保留、去重、Train 已看过滤。
- 负采样只从候选抽取、正负比例、无正候选用户记录、固定种子复现。
- LR / LightGBM 训练、NaN 处理、排序分数、特征重要性、保存/加载、固定种子复现。
- RankingService Top-K、去重、已看过滤、空候选、模型切换、缺失特征。
- 指标 @10/@20 完整、候选池 Recall、分层统计。
- 实验记录、失败状态、日志事件、配置序列化和实验 ID 唯一性。
- Batch 4 `metrics.csv` 已确认包含 @10/@20 的 Recall/Precision/NDCG/HitRate/
  Coverage；完整候选统计由本阶段补齐。

## 13. 复现

```bash
python scripts/run_batch5_ranking.py
python -m pytest -q
```

输出：`artifacts/ranking/models/`、`artifacts/ranking/datasets/`、
`reports/experiments/batch5/`、`docs/reports/batch5.md`。
