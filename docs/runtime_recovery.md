# 新机恢复与验收

适用于已有策略工作台换机、从备份恢复，或 Git 拉取后页面缺少历史数据。先确定要恢复的交易日、代码提交和使用的存储后端。交易日由发布记录给出，文件修改时间可能是迁移时间。

## 准备哪些文件

| 内容 | 仓库相对路径或来源 | 用途 |
| --- | --- | --- |
| 源码与生效配置 | Git，尤其是 `configs/strategies/`、`config/` | 确定模型路径、校验和、评分和展示口径 |
| 模型与发布证据 | 配置引用的模型文件、清单、回滚文件及对应的 `reports/` 决策和验收材料 | 恢复同一模型版本及其依赖；组合策略还需配置引用的 policy |
| 用户记录 | `web/data/operation_plans.json`、`web/data/review_records.json`、`data/research/similar_patterns/watchlist.json` | 操作计划、复盘和自选股名单。自选股和它的分析结果分别存放 |
| 已发布页面 | `data/publications/` 的发布目录、`state.json`、`tree/`、`current.json`，以及相应的 `data/artifact_registry/`、运行清单 | 页面按指针选择一代。需要回看旧日期时还要保留相应历史快照 |
| 行情与特征 | 该部署的 MySQL 备份或正式文件源，以及策略依赖的参考数据和特征目录 | 旧机备份可缩短恢复时间；Tushare 可重新拉取的源按活动依赖补齐 |
| 本机配置 | 通过受控渠道配置 `.env`，恢复本机 Python 环境和调度入口 | Token、SQL 凭据和绝对路径按新机配置 |

正式模型可能需要研究目录内的冻结参考集。Chan 日频评分默认从报告目录下的 `model_filter/chan_model_dataset.parquet` 读取参考数据。恢复其他版本的参考集会改变校准结果，需另行验证并记录决策。[模型与研究入口](research_workflows.md)

## 恢复顺序

1. 在空目录检查迁移包的相对路径。有校验清单时先核对备份；生产模型与发布清单之间的身份检查由项目正常执行。
2. 先备份新机已有用户记录，核对操作计划、复盘和自选股的新旧内容，保留换机后新增的记录、备注与提醒。只有已确认来源的缺失文件才直接恢复。
3. 选择正式存储。纯文件部署在 `.env` 设置下列两项，并检查启动进程是否已导出同名变量。使用 MySQL 的部署则恢复数据库、配置连接并核对正式行情日期。模型依赖的文件型补充源也要到位。
4. 在没有发布写入的窗口恢复目标发布目录和关联状态，确认指向的目录完整后再放置配套的 `current.json`。运行只读检查，再启动 Web 并执行页面验收。
5. 还需补跑时，用目标日期和原作用域执行统一刷新入口。代码会拒绝用早于正式行情最新日期的目标日覆盖较新水位；历史页面查询使用已提交的快照。[刷新验收](operations.md#刷新验收)

纯文件环境配置如下。

```dotenv
MARKET_DATA_BACKEND=file
MARKET_DATA_SQL_URL=
```

在仓库根目录核对当前发布目录和日期。

```bash
python - <<'PY'
import json
from pathlib import Path

base = Path("data/publications")
pointer = json.loads((base / "current.json").read_text())
generation = base / pointer["generation"]
state = json.loads((generation / "state.json").read_text())
assert state["status"] == "validated" and (generation / "tree").is_dir()
print(pointer["generation"], pointer.get("target_trade_date"), state["status"])
PY
```

服务启动后再查 `/api/health`、选股日历、选股默认查询和自选股分析。分别核对监听地址、页面交易日、自选股成员及评分日。具体请求与响应字段见 [API 核验示例](api.md#核验页面实际读取)。

## 发布切换中断

正常提交先保存该代的验证记录，再写 `data/publications/pending_commit.json`。服务启动和下一位发布写入者都会检查待完成的提交。恢复逻辑持有写锁，核对前一代、目标代、验证记录摘要和产物树后，再完成登记和指针切换。活动写入者仍持锁时，服务启动会让其继续处理。[发布实现](../src/quant/infrastructure/publication.py)

若恢复失败，保留待提交文件、两代的状态及日志用于定位。按失败原因核对目录缺失、父代不一致或验证记录变化。修复前持续使用已验证的可读版本；手工改日期、改验证状态或删除所有权锁会破坏后续判断。
