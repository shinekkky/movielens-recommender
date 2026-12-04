# Batch 6.2.1 用户状态识别器 完成报告

- **完成日期**：2026-12-04
- **项目目录**：`算法/suanfa`
- **阶段性质**：Batch 6.2.1 实现；未修改 Batch 1–5 业务逻辑、Batch 6.1 接口语义、
  数据切分、PopularRecommender、BaseRecommender。
- **数据边界**：分类器不读取任何数据；配置阈值来自 Batch 6.2.0 的 Train 分布审计。
- **Git 状态**：`算法/suanfa` 不是 Git 仓库，无法提供 `git diff`。RepoPilot 的
  `git status --short` 为空，未被修改。

---

## 1. 新增与修改文件

| 文件 | 操作 | 说明 |
|---|---|---|
| `src/strategy/user_state.py` | 新增 | `UserState`、`UserStateConfig`、`UserStateRecord`、`UserStateClassifier` |
| `configs/strategy.yaml` | 新增 | `user_state` 阈值配置（复用项目 `Config` 加载） |
| `tests/test_user_state.py` | 新增 | 72 项专项测试 |
| `src/strategy/__init__.py` | 修改 | 仅新增 `user_state` 模块导出；未改动 Batch 6.1 已有导出 |

**未修改**（已通过文件哈希确认）：

- `src/recall/*`（含 `base.py`、`popular.py`）
- `src/ranking/*`
- `src/evaluation/*`
- `src/data/*`
- `src/strategy/base.py`、`config.py`、`context.py`、`result.py`、`sources.py`、`trace.py`
- `configs/config.yaml`、`configs/ranking.yaml`

RepoPilot 目录未被读取或修改。

---

## 2. UserState 定义

```python
class UserState(StrEnum):
    COLD_START = "cold_start"
    LOW_ACTIVITY = "low_activity"
    NORMAL_ACTIVITY = "normal_activity"
```

- 使用 `StrEnum`，与 `RecallSource` 风格一致。
- 值为稳定小写字符串，可直接写入 `RecommendationContext.user_activity_level`，
  `json.dumps(UserState.NORMAL_ACTIVITY) == json.dumps("normal_activity")`。
- 未添加任何未经实现的状态（如 `NEW_USER`、`CHURNED` 等）。

---

## 3. UserStateConfig 配置

```python
@dataclass(frozen=True)
class UserStateConfig:
    low_activity_max_history: int = 20
    min_positive_history: int = 1
```

校验规则：

- `low_activity_max_history` 必须是非负整数（`>= 0`）。
- `min_positive_history` 必须是正整数（`>= 1`）。
- `bool` 不允许伪装成 `int`（`isinstance(value, bool)` 检查）。
- `float`、`str`、`None` 一律拒绝。
- 未知字段拒绝（`from_mapping` 报 `Unknown user_state config fields`）。
- 非映射输入拒绝。

**cold_start 阈值固定为 0，不配置化**：避免把“有历史用户”错误归类为冷启动。
这是 Batch 6.2.0 审计的明确要求。

配置加载方式（复用现有 `Config` 体系，不引入新依赖）：

```python
from src.utils.config import load_config
from src.strategy.user_state import UserStateConfig

config = UserStateConfig.from_config(load_config("configs/strategy.yaml"))
# low_activity_max_history=20, min_positive_history=1
```

`from_config` 读取可选的 `user_state` 段；段缺失时返回审计默认值，与
`StrategyConfig.from_config` 完全对称。`configs/strategy.yaml`：

```yaml
user_state:
  low_activity_max_history: 20
  min_positive_history: 1
```

`configs/config.yaml` 未被修改；`configs/strategy.yaml` 是独立文件，不与
`config.yaml` 冲突。

阈值依据（来自 Batch 6.2.0 审计，不在本阶段重新调参）：

- `low_activity_max_history=20`：Train 每用户总交互 P10≈21、min=16；
  20 与 `split.min_user_interactions=20` 对齐，命中底部约 9.16% 用户。
- `min_positive_history=1`：2 名用户有 Train 历史但 0 条正反馈，协同过滤不可用，
  必须归为 low_activity。

---

## 4. UserStateClassifier 核心逻辑

```python
class UserStateClassifier:
    def __init__(self, config: UserStateConfig | None = None) -> None: ...

    def classify(
        self,
        user_history_count: int,
        user_positive_history_count: int,
    ) -> UserState: ...

    def classify_record(self, record: UserStateRecord) -> UserState: ...

    def classify_many(
        self, records: Sequence[UserStateRecord]
    ) -> list[UserState]: ...
```

分类规则（阈值全部来自 `self.config`，不硬编码）：

```python
if history == 0:
    return COLD_START
if history <= low_activity_max_history or positive < min_positive_history:
    return LOW_ACTIVITY
return NORMAL_ACTIVITY
```

输入校验：

- `history` / `positive` 必须是非负整数；`bool`、`float`、`str`、`None` 拒绝。
- `positive > history` 拒绝（`UserStateError`）。
- 异常类型 `UserStateError(ValueError)`，与项目现有 `StrategyConfigError`、
  `RecallSourceError` 风格一致。

分类器边界（已逐条实现并测试）：

| history | positive | 状态 |
|---:|---:|---|
| 0 | 0 | COLD_START |
| 1 | 0 | LOW_ACTIVITY |
| 1 | 1 | LOW_ACTIVITY |
| 20 | 1 | LOW_ACTIVITY |
| 21 | 0 | LOW_ACTIVITY |
| 21 | 1 | NORMAL_ACTIVITY |
| 52 | 0 | LOW_ACTIVITY |
| 76 | 47 | NORMAL_ACTIVITY |

`classify_many`：

- 输入输出顺序一致。
- 空输入返回空列表。
- 单条非法记录抛 `UserStateError`，不静默跳过、不自动补齐。
- 拒绝字符串输入（避免把 `"abc"` 当成可迭代字符序列）。
- 批量结果与逐条 `classify` 完全一致（测试 `test_classify_many_matches_per_record_classify`）。
- `UserStateRecord` 只携带两个计数，不暴露 user_id 或其他个人信息。

分类器**不做**的事（与约束一致）：

- 不访问数据库、不读 parquet、不加载训练矩阵；
- 不访问 Validation/Test；
- 不自动获取用户历史；
- 不执行召回/排序/推荐；
- 不修改用户画像或 `RecommendationContext`。

---

## 5. RecommendationContext 集成

- `RecommendationContext.user_activity_level` 是 Batch 6.1 已有的 `str | None` 字段，
  本阶段**未修改其含义或类型**。
- 由调用方通过 `UserState.value` 写入，例如：

  ```python
  state = classifier.classify(history, positive)
  context = RecommendationContext(
      ...,
      user_activity_level=state.value,
  )
  ```

- `UserState.value` 是稳定字符串，`context.to_dict()["user_activity_level"]` 可直接
  `json.dumps`。
- 分类器不直接构造或修改 `RecommendationContext`。
- 测试 `test_context_other_fields_are_not_affected_by_activity_level` 确认写入
  `user_activity_level` 不影响 user_id、history 计数、candidate_count、
  request_top_k、available_recall_sources 等其他字段。

---

## 6. 测试覆盖

`tests/test_user_state.py`，72 项，全部通过。

### 6.1 UserState 枚举

- 值为稳定小写字符串。
- `json.dumps` 与等值字符串一致。

### 6.2 UserStateConfig

- 默认值与审计阈值一致（20 / 1）。
- 拒绝负数、0（min_positive）、bool、float、str。
- 允许 `low_activity_max_history=0`。
- `from_mapping` 读取阈值、拒绝未知字段、拒绝非映射。
- `from_config` 读取 `user_state` 段、段缺失用默认、拒绝非映射段/基。
- `to_dict` 可 JSON 序列化。
- 实际加载 `configs/strategy.yaml` 得到 20 / 1。

### 6.3 UserStateRecord

- 校验计数；拒绝负数、bool、float、str；拒绝 positive > history。

### 6.4 classify 基础

- 8 个基础用例（0,0 / 1,0 / 1,1 / 20,1 / 21,0 / 21,1 / 52,0 / 76,47）。
- 额外覆盖 16,11（low）、1851,1206（normal，对应最大历史用户）。

### 6.5 参数边界

- `history=20` 与 `history=21` 边界。
- `positive=0` 与 `positive=1` 边界。
- `positive == history`（5,5 与 50,50）。
- 自定义阈值（50 / 10）下 4 个用例。

### 6.6 非法输入

- 负数、bool、float、str、None 全部拒绝。
- `positive > history` 拒绝。

### 6.7 classify_many

- 顺序一致、空输入、逐条一致性。
- 单条非法不静默跳过。
- 拒绝字符串输入、拒绝非序列。

### 6.8 状态随时间变化

- 同一用户 0→5→20→21→100 历史下 cold→low→low→normal→normal。
- 证明状态不永久写死，只用请求时点前计数。

### 6.9 上下文集成

- 三种状态值均可写入 `user_activity_level`。
- `to_dict` 可序列化。
- 写入 `user_activity_level` 不改变其他字段。

---

## 7. 实际测试结果

| 检查项 | 结果 |
|---|---|
| Batch 6.2.1 专项测试 | `72 passed in 0.12s` |
| 完整 pytest | `576 passed in 37.84s` |
| 原有 504 项保留通过 | 是（576 = 504 + 72） |
| Ruff lint | `All checks passed!` |
| Ruff format check | `110 files already formatted` |
| pip check | `No broken requirements found.` |
| RepoPilot git | 干净，`52e83b3`，未修改 |
| `算法/suanfa` Git | 不是 Git 仓库，无法 `git diff` |

---

## 8. 兼容性检查

- `StrategyConfig` 默认构造与 `from_config` 调用方式未变（哈希稳定）。
- `RecommendationContext` 字段含义未变；`user_activity_level` 仍是 `str | None`。
- `src/strategy/__init__.py` 只新增导出，未删除或重命名 Batch 6.1 符号。
- `configs/config.yaml`、`configs/ranking.yaml` 未修改。
- `BaseRecommender`、`PopularRecommender` 未修改（哈希稳定）。
- 未引入新依赖；`UserStateError` 继承 `ValueError`，与项目异常风格一致。
- `configs/strategy.yaml` 通过现有 `load_config` 加载，不新增配置加载逻辑。

---

## 9. 已知问题

1. `算法/suanfa` 不是 Git 仓库，本报告无法提供 `git diff` 级别变更证明；改用
   文件哈希与 `find -newer` 列表证明改动范围。
2. 冷启动用户在离线切分中为 0（Batch 6.2.0 已确认），本阶段的 `COLD_START`
   分支在真实数据上暂无命中样本，仅由单元测试覆盖；真实新用户场景需在
   Batch 6.2.2 通过隔离历史模拟验证。
3. `UserStateConfig` 只配置两个阈值；`cold_start` 固定为 0，不可配置（设计决策）。
4. `classify_many` 接受 `Sequence[UserStateRecord]`，不直接接受原始元组，
   以避免位置参数误用；调用方需先构造 `UserStateRecord`。
5. 本阶段未实现 `PopularFallbackStrategy`、电影状态识别、策略路由，按约束
   不提前进入 Batch 6.2.2 / 6.2.3。

---

## 10. 结论

- 已实现 `UserState`、`UserStateConfig`、`UserStateRecord`、`UserStateClassifier`。
- 已新增 `configs/strategy.yaml` 并复用现有 `Config` 加载。
- 已通过 72 项专项测试与 576 项完整测试，Ruff lint/format、pip check 全部通过。
- 未修改 Batch 1–5 业务逻辑、Batch 6.1 接口语义、数据切分、Popular/BaseRecommender。
- RepoPilot 未被修改。

**Batch 6.2.1 完成，Batch 6.2.2 尚未开始。等待验收。**
