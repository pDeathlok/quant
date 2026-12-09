# 每日运行与故障排查

本文面向日常维护者，说明如何执行、调度、验证和恢复每日刷新。

## 运行前检查

从仓库根目录执行：

```bash
source .venv/bin/activate
python -c "import pandas, tushare, fastapi; print('dependencies ok')"
PYTHONPATH=src python -c "import os; from quant.routine.paths import PROJECT_ROOT; print(PROJECT_ROOT, bool(os.getenv('TUSHARE_TOKEN')))"
```

期望看到项目根目录和 `True`。`quant.routine.paths` 会自动加载仓库根目录的 `.env`，且不会覆盖已经导出的环境变量。

服务健康检查：

```bash
curl --fail http://127.0.0.1:8088/api/health
```

期望响应：

```json
{"status":"ok","service":"quant-webapp"}
```

## 前端静态交付验证

HTML 每次重新验证，JS/CSS 缓存一小时并通过版本参数更新。服务对大于 1 KiB 的响应启用 gzip。
部署或重启后使用真实 GET 请求检查响应头：

```bash
curl --compressed -D - -o /dev/null http://127.0.0.1:8088/app.js
curl --compressed -D - -o /dev/null http://127.0.0.1:8088/styles.css
```

两项响应都应包含：

```text
content-encoding: gzip
cache-control: public, max-age=3600
vary: Accept-Encoding
```

如需比较传输量，分别请求 identity 与 gzip；不要用 `HEAD` 判断 gzip，因为无响应体时中间件可以不压缩：

```bash
curl -H 'Accept-Encoding: identity' -o /dev/null \
  -w 'bytes=%{size_download} time=%{time_total}\n' http://127.0.0.1:8088/app.js
curl --compressed -o /dev/null \
  -w 'bytes=%{size_download} time=%{time_total}\n' http://127.0.0.1:8088/app.js
```

## Web 服务常驻运行（macOS）

不要用普通终端后台进程长期托管 Web 服务；会话退出、开发工具回收子进程或机器重启后，进程不会自动恢复。项目提供 `launchd` 用户服务，登录后自动启动，退出时自动拉起：

```bash
scripts/webapp_service.sh install
scripts/webapp_service.sh status
```

日常管理：

```bash
scripts/webapp_service.sh restart
scripts/webapp_service.sh logs
scripts/webapp_service.sh stop
scripts/webapp_service.sh start
```

服务标识是 `com.didi.quant.webapp`，应用日志统一写入 `.run/webapp.log`，按 5MB 轮转并保留 2 个备份（总量约 15MB）。launchd 的标准输出和错误输出定向到 `/dev/null`，避免与应用日志重复累积；`scripts/webapp_service.sh logs` 可持续查看轮转日志。安装脚本会优先选用项目 `.venv`，其次选用已包含项目依赖的 Miniforge/Conda Python；也可用 `QUANT_PYTHON=/absolute/path/python` 显式指定。

更新服务启动参数或 launchd 配置后使用 `install`，不要只执行 `restart`，因为 `install` 会重新生成并加载 plist。若完整刷新正在运行，先等待终态，再执行安装，避免中断当日任务：

```bash
curl http://127.0.0.1:8088/api/selector/refresh-latest/status
scripts/webapp_service.sh install
scripts/webapp_service.sh status
curl --fail http://127.0.0.1:8088/api/health
```

## 执行每日任务

推荐生产命令：

```bash
python scripts/run_daily_web_refresh.py
# 同一编排的 CLI：PYTHONPATH=src python -m quant.routine.cli web-refresh
```

- 该入口与页面“更新全部”共用 Web 编排、断点续跑和状态记录。
- 兼容命令 `daily --refresh-data` 会委托到这个入口，不再维护第二套生产步骤。
- 只有维护或诊断时才使用 `daily --direct-pipeline`；它不会替代生产调度。

命令结束时输出本轮 manifest 路径。状态文件也会记录该路径，可在仓库根目录查询。

```bash
python -c "import json; from pathlib import Path; s = json.loads(Path('data/routine/latest_refresh_status.json').read_text()); print(s.get('manifest_path') or '本轮状态尚无 manifest 路径')"
```

正式入口会先从当前生产产品和晋级模型反推活动依赖，只刷新该 scope 真正使用的数据。当前左侧 RankNet 已将 moneyflow、margin_detail、龙虎榜及所需指数纳入生产闭包；这些源会按合同刷新。`tradability`、holder-trade 等未被活动消费者要求的研究输入不会被顺带日更。

### 刷新验收

不要只看页面进度 100% 或 `latest_refresh_status.json` 的最后一条状态：单页任务也会覆盖它。用脚本返回的运行清单匹配 `run_id`、`scope` 和目标交易日，再逐项核对：

| 层次 | 核验依据 | 全量验收条件 |
| --- | --- | --- |
| 脚本终态 | 退出码、`manifest_path`、`started_at`、`finished_at` | 正常退出，`status=success`，`failed_count=0`；`skipped` 不是完成刷新 |
| 历史底层 | `data/routine/historical_integrity_latest.json` | 审计覆盖目标日且 `failure_count=0`；单独记录 `warning_count` |
| 当日产物 | 对应运行的 `result.dependency_postflight` 与 `data/contracts/daily_dependencies/*-postflight.json` | 目标日匹配、`status=success`、`freshness_audit.status=success`，且 `refresh_node_ids` 为空 |
| 历史变更 | `data/routine/daily_basic_dirty_dates.json` | 变更待重算清单已清空；未清空不能称依赖缓存已齐全 |
| 发布与读取 | `result.publication`、`data/publications/current.json`、浏览器实际请求 | 发布代和目标日一致；响应确实读到目标日，且不是旧快照或临时计算失败 |
| 当日股指 | `result.index_futures`、`GET /data/index-futures/signal.json` | 当日任务要求预案时已成功，`signal_date` 是目标日；`execution_date` 是下一交易日 |

信号、行情、评分等 exact-date 节点必须与目标日一致；财报、研报等事件源验证的是轮询覆盖日期，不要求当天一定有新公告。已发布的股票代和股指同日预案是两个验收项，后者失败不能把前者也报成未发布。接口和代际校验示例见 [API 参考](api.md#核验页面实际读取)。

完整合同和新增策略/因子的维护流程见 [每日依赖注册表](daily_dependency_registry.md)。

首次启用或需要重建历史回测输入时，按本地正式日线中实际存在的交易日回填。该命令只使用 Tushare；上市、退市和暂停上市证券会合并后再按每个日期过滤，已有分区默认跳过：

```bash
PYTHONPATH=src python -m quant.routine.tradability_refresh \
  --start 20200101 --end 20260731
```

需要覆盖重拉时显式增加 `--force`。每次回填会写入 `data/raw/source_audit/*_tradability/manifest.json`；任一日期失败时进程返回非零。大范围回填受 Tushare 权限和限频影响，先用一个月验证权限，再逐年执行。

## 当前排名、页面覆盖与记录备份

- 左侧生效配置：`configs/strategies/left_side_unified.yaml`；应用组合：`configs/strategies/application_portfolio.json`；ETF 排名修正：`configs/strategies/short_etf_rank.json`。候选发布及回滚清单位于 `configs/releases/`，模型文件需单独恢复并核对哈希。详见 [研究与生产入口](research_workflows.md)。
- `all` 先发布短线、缠论、长线、可转债、配债股、多状态右侧和自选池，再更新当天股指开仓预案。多状态右侧继续使用 `byd` 作用域。新增页面时登记其刷新归属。
- 股指开仓预案是全量任务的最后一步，也可通过独立接口手动更新；子进程单次限时 300 秒。日志位于 `data/research/index_futures/workspace_live/refresh.log`，历史研究仍冻结至 2026-11-06。见 [股指工作台](strategies/index_futures_workspace.md)。
- 操作计划和复盘是用户记录；备份 `web/data/` 时应包含 `operation_plans.json` 与 `review_records.json`。这些文件不在 Git 中，刷新不会替用户重建，不能当作可随意删除的派生缓存。
- 日更结果中的页面覆盖信息用于确认归属和观测状态，不替代源日期、质量、模型身份及发布门禁。相似走势只有同日评分和策略标记完成后才能成功。

## B1 历史模型兼容与发布

以下为 B1 历史模型维护入口，当前左侧默认排名已由上述 RankNet 配置接管；运行历史训练命令不等于切换当前生产排名。


正式回测使用 `models/production/b1/` 下的五个统一模型：`up5_es`、`up8_es`、`up10_es`、`down2_es`、`down3_es`。模型必须使用与 `data/features/b1/training_xgb_project_vars.parquet` 一致的统一特征定义；生产目录只保留当前发布，旧模型不再作为运行时回退。

发布新模型时先写入候选目录并完成三层验证：模型 test/OOT AUC、2025 校准与 2026 独立验证、正式组合全量回测。正式组合还必须通过 `reports/b1/current/model_compatibility_audit.json` 中的样本量、平均收益和 PF 门禁，状态为 `valid` 后才允许生成每日计划。`configs/strategies/b1_selected.yaml` 是发布 ID、模型目录、阈值和退出规则的唯一正式来源；正式回测和 Web 每日计划共同消费它。

从已审计特征缓存快速重训候选模型：

```bash
PYTHONPATH=src:scripts/research python scripts/research/train_b1_tushare_models.py \
  --reuse-dataset \
  --dataset-out data/features/b1/training_xgb_project_vars.parquet \
  --model-dir models/research/b1_candidate \
  --report-dir reports/b1/research/b1_candidate
```

候选验证可通过 `B1_FORMAL_MODEL_DIR` 和 `B1_FORMAL_OUTPUT_DIR` 隔离模型与报告；不要直接覆盖 `reports/b1/current`：

```bash
B1_FORMAL_MODEL_DIR=models/research/b1_candidate \
B1_FORMAL_OUTPUT_DIR=reports/b1/candidate \
PYTHONPATH=src python -m quant.research.b1_formal_combos
```

兼容脚本 `scripts/research/analyze_b1_formal_combos.py` 只转发到上述包内任务；生产编排不再执行研究脚本路径。

## 调度说明

项目提供可重复执行的每日任务，但不内置 cron/launchd 常驻调度。调度器需要满足：

1. 工作目录是仓库根目录。
2. 使用安装了项目依赖的 Python。
3. 同一时刻最多一个完整任务，避免覆盖相同日期的缓存。
4. 将标准输出和错误输出写入受轮转管理的日志。
5. 在 A 股收盘且 Tushare 日线更新后执行。

调度命令本体为：

```bash
cd /absolute/path/to/quant && .venv/bin/python scripts/run_daily_web_refresh.py
```

把 `/absolute/path/to/quant` 替换为部署机器上的仓库绝对路径。不要把 Token 或数据库密码直接写进调度配置；保存在权限受控的 `.env` 中。

本机部署的每日 LaunchAgent 为 `com.didi.quant.daily-refresh`，在上海时区的周一至周五 15:55 触发，脚本再检查交易日历。仓库自带的 `webapp_service.sh install` 安装 Web 服务；迁移每日任务还需恢复其 LaunchAgent、解释器和入口路径。在 macOS 上分别检查两项任务及实际监听地址。

```bash
launchctl print "gui/$(id -u)/com.didi.quant.webapp"
launchctl print "gui/$(id -u)/com.didi.quant.daily-refresh"
lsof -nP -iTCP:8088 -sTCP:LISTEN
```

## 手工刷新页面工作区

在页面点击“更新全部”，或通过 API：

```bash
curl -X POST http://127.0.0.1:8088/api/selector/refresh-latest \
  -H 'Content-Type: application/json' \
  -d '{"scope":"all"}'
```

查询进度：

```bash
curl http://127.0.0.1:8088/api/selector/refresh-latest/status
```

只补跑单个工作区时，将作用域替换为 `short`、`chan`、`long`、`cb`、`cbAllotment`、`byd` 或 `similar`。后台状态同时持久化到 `data/routine/latest_refresh_status.json`。

运维补跑指定日期用同一个入口，例如：

```bash
python scripts/run_daily_web_refresh.py --trade-date 2026-11-20
python scripts/run_daily_web_refresh.py --trade-date 2026-11-20 --scope byd
```

单页补跑不等于补齐该日全量产物。目标日全量未发布时，应补跑 `all`；不要用单页结果替代全量验收。

## 例行一键刷新脚本

日常定时任务优先调用同一个脚本，让它自己完成交易日判断、服务检查/启动、触发“更新全部”、进度打印，以及失败后的自动重试：

```bash
cd /absolute/path/to/quant && python3 scripts/run_daily_web_refresh.py
```

也可以走现有 CLI：

```bash
cd /absolute/path/to/quant && PYTHONPATH=src python3 -m quant.routine.cli web-refresh
```

脚本默认行为：

1. 读取项目 `.env`。
2. 获取 `.run/daily_web_refresh.lock` 跨进程锁；已有任务运行时立即返回 `busy`，不启动第二套写盘任务。
3. 用 Tushare `trade_cal` 判断当天是否为 A 股交易日；非交易日跳过，无法可靠确认时按失败处理。
4. 定时脚本和 CLI 默认复用健康服务。需要重载代码时显式使用 `--restart-service`；已有活动任务时先接管监控。
5. 检查 `http://127.0.0.1:8088/api/health` 和前端首页 `http://127.0.0.1:8088/`，确认前后端已就绪。
6. 触发 `POST /api/selector/refresh-latest`，作用域默认 `all`。
7. 轮询 `/api/selector/refresh-latest/status`。网页显示已完成步数、当下的状态消息和各步骤状态。并行步骤先完成时只增加相应步数，总步数进度不表示剩余耗时。
8. 当日 Tushare 数据为空、行数不足或关键字段覆盖率未达标时，每 10 分钟重新获取一次，直到北京时间 17:20；不足 10 分钟时缩短最后一次等待，在 17:20 做最终检查，仍缺失才失败。此类等待不消耗总入口的 3 次普通错误重试额度；日线和 `daily_basic` 在当前步骤内等待并更新进度，不重复启动整套策略计算。数据已齐、正在计算的任务不会因超过 17:20 被中断。权限、网络及计算错误仍按原有普通重试规则处理，其他 `failed/error` 终态重试继续复用服务端断点。
9. 股票策略发布后，全量任务最早于北京时间 18:00 生成股指开仓预案。网页进度和同一次任务的清单均记录此步骤。未通过数据或模型检查时，每隔至多 10 分钟单独重试至 19:00；19:00 后才进入这一步则立即检查一次。仍未发布会保留上一份预案，并在全量任务的 `result.index_futures` 和定时入口的退出码中报错；已发布的 7 个页面不受影响。历史日期补跑与单页任务跳过股指步骤。
10. 每次 Web 刷新终态都会保存独立的 `data/routine/<运行时间>_<run_id>/manifest.json`，其中包含每一步的状态、起止时间、耗时、结果和错误；`latest_refresh_status.json` 只作为最新状态指针。
11. 服务端刷新开始前自动清理缓存：手工回测生成的长线研究缓存只保留最近 2 组，相似走势正式向量只保留最新一套，smoke 测试向量缓存全部删除，Tushare 单股请求缓存保留最近 7 天。Tushare `daily_basic` 请求缓存也保留最近 7 天，但只有对应正式文件存在且非空时才删除。已被合并可转债日线覆盖的逐日请求缓存会删除；B1 时间戳研究报告每类保留最近 2 版，可重建的超大 trade-samples 只保留最新 1 版，内容相同的 `latest` 文件使用硬链接去重。策略快照保留 30 天、每个业务分组最多 10 个日期；workspace 快照保留 14 天、每组最多 3 个日期；数据源审计保留 30 天且最多 10 次；routine 历史运行保留 14 天且最多 5 次。每个业务分组最新一期始终保留，对应 MySQL 快照表同步执行相同规则。
12. 自选池目标向量、当日评分与历史参考向量库是不同产物。参考库通常在周五 15:00（北京时间）后、周五数据就绪时更新；目录损坏、缺失、过期或显式强制时按修复策略处理，不受正常周更窗口限制。核对分析响应中的 `target_date`、`watchlist_score_dates`、`cache.reference_library_source_trade_date` 和 `cache.reference_library_refreshed_at`，不要仅凭文件修改时间判断是否重建。
13. B1 与 Z 当日候选先取 symbol 并集，只计算一次 147 项目因子；B1 原缓存保留 B1 gate 语义，Z 优先复用 `active_candidate_project_features.parquet`，缺失 symbol 才补算。
14. 模型 artifact 与策略/因子 `contract_sources` 都按内容哈希复用；只有版本变化才重新编译模型特征合同并把对应下游标为 dirty。

左侧 RankNet 与组合策略共用按目标日和封存输入分区的特征缓存。在两个特征清单的 `shared_blocks` 分别看 `computed_symbols` 和 `reused_symbols`，将实际计算和等待源数据、封存及发布耗时分开比较。排序特征缓存清理见[因子执行契约](factor_execution_and_parallelism.md#排序模型的共享执行契约)。

清理逻辑也会在 `daily` CLI 开始前执行。需要单独维护或立即释放空间时可运行：

```bash
cd /absolute/path/to/quant && PYTHONPATH=src python3 -m quant.routine.cli cache-cleanup
```

`cache-cleanup` 会真正删除满足条件的文件和 MySQL 快照行，不是预览命令。正式行情位于 `data/raw/` 或 MySQL 行情表，不会因为普通请求缓存过期而被删除；`daily_basic` 请求缓存只有在对应正式 Parquet 已存在且非空时才允许删除。

## 缓存清理生效验证

清理规则在完整刷新开始时执行。因此，如果代码是在当天刷新完成后才部署，空间不会立刻下降；下一次完整刷新开始后才会自动清理。部署后的下一个交易日按以下顺序验证：

```bash
# 1. 确认完整刷新已结束
curl http://127.0.0.1:8088/api/selector/refresh-latest/status

# 2. 查看主要目录占用
du -sh \
  data/cache/source_merge/tushare \
  data/research/long_dividend_quality \
  data/research/similar_patterns/vector_cache

# 3. smoke 缓存应不存在；find 无输出即符合预期
find data/research/similar_patterns -maxdepth 1 \
  -type d -name 'vector_cache*smoke*' -print

# 4. 参考库元数据应记录最近一次全量重建时间和 7 天周期
find data/research/similar_patterns/vector_cache -maxdepth 3 \
  -name _refresh_metadata.json -print
```

2026-07-21 优化部署前的实测基线和预期稳态如下。数值会随股票数量、Parquet 编码和配置变化，应作为容量量级而不是严格告警阈值：

| 内容 | 部署前 | 清理后/稳态预期 | 说明 |
| --- | ---: | ---: | --- |
| Tushare 请求缓存 | 约 3.29 GiB | 约 0.22–0.25 GiB | 单股日线及有正式副本的 `daily_basic` 保留 7 天 |
| 长线研究中间缓存 | 约 13.68 GiB | 约 0.6–0.8 GiB | 只保留最近 2 组；生产刷新不再新增大缓存 |
| 相似走势正式向量 | 约 1.91 GiB | 约 1.9 GiB | 只保留一个配置版本，每 7 天最多全量更新一次 |
| 相似走势 smoke 向量 | 约 0.21 GiB | 0 | 全部删除，不再纳入生产保留范围 |
| 快照、审计和 routine 历史 | 约 0.04 GiB | 约 0.01 GiB | 同时受天数和最大版本数限制 |
| **以上合计** | **约 19.13 GiB** | **约 2.8–3.0 GiB** | 预计释放约 16 GiB |

MySQL 快照执行相同的定期删除规则，但 InnoDB 删除行后通常先释放为表内可复用空间，数据库文件未必立即缩小；这不代表清理没有生效。

常用参数：

- `--max-attempts 3`：最多触发几次刷新。
- `--poll-seconds 20`：轮询间隔。
- `--no-progress-timeout 2100`：本地监控无进展超时秒数。
- `--log-file .run/daily_web_refresh.log`：自动启动 web 服务时的日志文件。
- `--pid-file .run/daily_web_refresh.pid`：常驻后台 web 服务的 pid 文件。
- `--restart-service`：仅在明确需要重启脚本托管的 Web 服务时使用；若已有刷新任务运行，脚本会跳过重启并接管监控。
- `--frontend-url http://127.0.0.1:8088/`：前端首页健康检查地址；默认由 `--base-url` 推导。

## 资源与限流配置

| 变量 | 默认值 | 调整建议 |
| --- | --- | --- |
| `ROUTINE_DAILY_LOOKBACK_DAYS` | `0` | 数据修订时增加回看天数 |
| `ROUTINE_DAILY_WORKERS` | `4` | Tushare 限频时降低 |
| `ROUTINE_DAILY_SLEEP` | `0.08` | 遇到限频时提高到 `0.25` 或更高 |
| `ROUTINE_DAILY_FINAL_RETRY_ROUNDS` | `2` | 最终失败较多时谨慎增加 |
| `ROUTINE_DAILY_FINAL_RETRY_WORKERS` | `4` | 限频时降低 |
| `ROUTINE_DAILY_FINAL_RETRY_SLEEP` | `0.8` | 最终重试仍限频时提高 |
| `ROUTINE_DAILY_AVAILABILITY_RETRY_FAILURES` | `12` | 历史日线或非缺失错误的可用性探测失败预算；当日缺失改用 17:20 截止规则 |
| `ROUTINE_DAILY_AVAILABILITY_RETRY_INTERVAL` | `600` | 历史日线或非缺失错误的可用性探测间隔，单位秒；当日缺失固定每 600 秒重试 |
| `ROUTINE_DAILY_BATCH_MIN_COVERAGE_RATE` | `0.995` | 单交易日全市场行情覆盖率门禁；低于阈值阻断发布 |
| `MARKET_DATA_SQL_BATCH_SIZE` | `5000` | 统一行情表批量 upsert 行数；遇到 `max_allowed_packet` 限制时降低 |
| `ROUTINE_DAILY_BASIC_WORKERS` | `4` | `daily_basic` 按交易日拉取的并发数；限频时降低 |
| `ROUTINE_DAILY_BASIC_SLEEP` | `0.25` | `daily_basic` 请求最小间隔；限频时提高 |
| `ROUTINE_DAILY_BASIC_RETRIES` | `3` | `daily_basic` 普通失败重试次数；当日字段/行数缺失每 600 秒重试至北京时间 17:20 |
| `ROUTINE_DAILY_BASIC_MIN_COVERAGE_RATE` | `0.98` | `daily_basic` 相对当日正式行情股票数的最低覆盖率 |
| `ROUTINE_TRADABILITY_MIN_COVERAGE_RATE` | `0.98` | `stk_limit` 对当日有效证券范围的覆盖率门禁；低于门槛不发布 |
| `ROUTINE_TRADABILITY_RETRIES` | `3` | 可交易性三个 Tushare 接口的单日重试次数 |
| `ROUTINE_TRADABILITY_RETRY_SLEEP` | `0.5` | 单接口线性退避的基础秒数 |
| `ROUTINE_TRADABILITY_BACKFILL_SLEEP` | `0.5` | 历史回填不同交易日之间的等待秒数 |
| `ROUTINE_MARKET_REGIME_LOOKBACK_DAYS` | `252` | 市场状态读取正式行情的自然日窗口；必须至少 90 |
| `TUSHARE_STOCK_BASIC_TTL_HOURS` | `24` | `stock_basic` 请求缓存最长有效时间；同一流水线内复用，避免重复请求 |
| `ROUTINE_FINANCIAL_PERIODS` | `5` | 每日通过 Tushare VIP 分页重拉的最近报告期数，覆盖 TTM 所需上年同期 |
| `ROUTINE_FINANCIAL_SLEEP` | `0.15` | 财务 VIP 请求之间的最小间隔秒数 |
| `ROUTINE_TOTAL_WORKERS` | CPU 核数 | 全 DAG 及嵌套子任务共享 CPU 配额 |
| `ROUTINE_IO_SLOTS` | `4` | I/O 配额；左侧分区读取最多占 2 槽，设 1 时串行 |
| `ROUTINE_MEMORY_BUDGET_MB` | `8192` | 调度内存预算；左侧声明 6144 MB，预算不足会阻断 |
| `ROUTINE_DB_CONNECTIONS` | `8` | 共享数据库连接预算 |
| `ROUTINE_FEATURE_WORKERS` | `8` | 内存或 CPU 紧张时降低 |
| `ROUTINE_FEATURE_EXECUTOR` | `processes` | CPU 密集的特征计算默认使用多进程；调试时可改为 `threads` |
| `ROUTINE_DAILY_BASIC_MIN_MATCH_RATE` | `0.98` | B1 增量候选与 `daily_basic` 匹配率门禁；不建议调低 |
| `B1_FEATURE_MAX_SYMBOL_ERROR_RATE` | `0.001` | B1 特征构建允许的单股异常比例；超过即失败 |
| `ROUTINE_CHAN_WORKERS` | `4` | 缠论增量候选扫描并发数；Web 每日更新并行阶段上限为 4 |
| `ROUTINE_RIGHT_SIDE_WORKERS` | `6` | 右侧统一因子并发数；等待模型评分释放资源后与缠论并行，持续 CPU 总预算不超过 10 workers |
| `ROUTINE_WEB_WORKSPACE_WORKERS` | `6` | 下游接口限频或机器负载高时降低 |
| `SIMILAR_PATTERN_CACHE_WORKERS` | `4` | 相似向量计算占用高时降低 |
| `SIMILAR_PATTERN_FORCE_VECTOR_CACHE` | 空 | 设为 `1` 可在下一次相似走势刷新时强制重建全市场参考库；正常每日任务无需设置 |

一次运行同时包含多层并发。B1 特征缓存与全市场规则信号各自会使用多进程，外层默认依次执行，避免两个进程池争抢同一批 CPU；可转债、配债股和市场过渡在共享数据就绪后提前执行；相似走势向量分析也可提前启动，最后再汇合同日评分与只读策略标记。每日计划、Dashboard、模型评分与缠论评分也会并行，其中两类评分各自最多使用 4 个 worker。不要盲目把每个并发参数都调大；优先观察内存、CPU、Tushare 限频和 MySQL 写入延迟。

日线正式存储为 MySQL `market_daily` 与年月分区 Parquet 镜像。每日刷新只更新当天所在月份，旧的 `data/raw/daily/*.parquet` 逐股票文件和 `daily_XXXXXX_XX` MySQL 分表不再使用。

B1-family 与 z-skill 的生产信号刷新一次读取统一行情分区，再按股票分组交给多进程计算。每日流程不自动物化逐股票因子缓存，避免数千个小文件和额外 I/O。

日线和 `daily_basic` 完成后，流水线按活动依赖注册表刷新参考数据：`stock_basic` 每日轻量轮询，沪深300按最新日期回看 10 天增量合并，`fina_indicator` / `income` / `cashflow` 通过 VIP 接口重拉最近 5 个报告期，并更新 `v44` 使用的全市场分析师一致预期快照。`stk_limit` / `suspend_d` / `stock_st` 组成的 tradability 快照当前没有生产消费者，只在研究或显式回填任务中刷新。随后只读本地正式行情和沪深300生成市场状态。同一交易日重试只会复用合同哈希和日期都通过门禁的检查点。所有写入都使用业务唯一键去重和临时文件原子替换；审计位于 `data/raw/source_audit/*_reference_data/manifest.json`。

若任务在共享数据刷新之后失败，当天重试会评估能否复用已通过门禁的日线、`daily_basic` 和参考数据，从特征计算阶段续跑；复用前必须同时满足源清单预期交易日、本地统一行情日期和 `daily_basic` 日期一致。若核心与扩展股票池已经完成，则从下游工作区或快照阶段续跑。缺少源检查点或日期不一致时会重新执行源刷新，不从下游产物反推“源已成功”。跨日任务不会复用旧检查点。

长线、茶大和三倍量策略的当前生产选择也来自 `configs/strategies/*.yaml`；每日刷新清缓存时重新加载。可转债趋势增强 YAML 明确标记为 `research_only`，不会被误认为 Web 生产策略。

### 判断重试花在哪里

先从 `data/routine/latest_refresh_status.json` 的 `manifest_path` 定位这一轮，再查看清单的 `result`。并行步骤会重叠，整轮耗时取开始和结束时间之差。

| 要回答的问题 | 证据 |
| --- | --- |
| 旧行情是否重新核验 | `historical_integrity.reused_months`、`audited_months`、`failure_count`。按月比对行情与基础数据内容、交易日历和审计规则；源修复标记每次检查。 |
| 封存耗时多少 | `market_snapshot.export_seconds`、`capture_metrics`、`export_bytes`。审计缓存与供评分使用的封存输入各自记录。 |
| 算子在等待还是计算 | `feature_stage_dag.operation_metrics` 与 `output_dag.operation_metrics` 下的 `queue_seconds`、`checkpoint_probe_seconds`、`execution_seconds`、`checkpoint_reused`。旧清单可能缺少新增字段。 |
| 已计算但仍显示旧日期 | 检查 `dependency_postflight`、`publication` 和当前指针。若提交元数据写入中断，按[发布恢复流程](runtime_recovery.md#发布切换中断)核对。 |

## 常见故障

### Tushare Token 缺失或失效

现象：数据刷新立即失败，日志包含 Token、权限或接口访问错误。

处理：

1. 检查 `.env` 中存在 `TUSHARE_TOKEN`，且没有多余引号或空格。
2. 重新执行健康检查中的 Python 环境命令，确认输出 `True`。
3. 使用较小范围手工刷新验证账号权限，再重跑每日任务。

### 请求限频、超时或连接重置

处理：

```dotenv
ROUTINE_DAILY_WORKERS=2
ROUTINE_DAILY_SLEEP=0.25
ROUTINE_DAILY_FINAL_RETRY_WORKERS=2
ROUTINE_DAILY_FINAL_RETRY_SLEEP=1.5
```

重跑同一任务是安全的；日线和工作区按稳定键覆盖或替换，不会产生无限重复记录。

### MySQL 不可用

现象：连接超时、认证失败，或页面无法命中历史工作区快照。

处理：

1. 检查 `MARKET_DATA_SQL_URL`、网络和账号权限。MySQL 后端不会因连接失败自动切换到文件后端。
2. 本地诊断需要用镜像时，显式设置 `MARKET_DATA_BACKEND=file`，并先核对镜像日期与覆盖率。不要把诊断输出发布为生产代。
3. 恢复生产 MySQL 后重跑原入口，并按[刷新验收](#刷新验收)核对结果。

### 单个 Tab 失败

并行分支可能继续计算，但缺少必需工作区会阻止全量发布。先看对应运行的 `steps`、`error` 和 `result`，再用该页实际请求区分“产物没生成”“没发布”和“读取超时”。

处理：

1. 找到失败的工作区键和错误。
2. 确认共享行情已经成功。
3. 启动 Web 服务后，用对应 `scope` 单独补跑。
4. 重新查询刷新状态，并检查页面更新时间。

### 刷新状态长期停在 running

后台状态有超时和进程中断识别，但异常退出后仍应核对：

```bash
curl http://127.0.0.1:8088/api/selector/refresh-latest/status
```

Web 重启后，独立刷新进程可以继续运行。查看响应的 `job_active`、`run_id`、`heartbeat_at` 和 `.run/web-refresh-worker.log`。独立进程持有所有权锁期间，服务返回持久化进度；进程退出且状态仍为 queued/running 时，服务将其标记为失败。确认终态后用原日期和作用域重试。

### 页面数据日期没有变化

依次检查：

1. 当天是否为交易日，Tushare 是否已经发布当日日线。
2. manifest 的 `refresh_data` 是否成功，最新行情日期是否前进。
3. 对应工作区步骤是否成功。
4. 检查请求的 `signal_date`、工作区变体和响应的 `X-Quant-Generation`，确认读取的就是目标发布代。
5. 日期字段比 `generated_at` 更可靠。日期正确但 GET 超时时，先排查读取路径是否在请求中联网或重算；不要直接当作上游缺数据继续全量重跑。

### BYD 历史分钟训练数据（兼容入口）

当前市场过渡页面沿用 `byd` scope，但不等于历史分钟做T工作区。以下说明仅针对旧 BYD 兼容入口：BYD 显式刷新会先检查历史训练样本，再生成工作区；普通页面读取不会发起分钟行情下载。历史样本沿用依赖合同的 60 天 SLA，不代表当天实时特征。

- 数据源顺序为 Tushare `stk_mins`、AkShare、BaoStock。Tushare 分钟权限及限频独立于日线接口；不能因为日线可用就假定分钟接口可用。
- Tushare/AkShare 的原始分钟价格使用 Tushare `adj_factor` 统一前复权；AkShare 的近期历史覆盖不足时不能替代多年训练集。可选备用依赖为 `pip install '.[data-fallback]'`。
- 来源变更或历史复权基准变化时重建完整分钟历史，禁止拼接不同来源或猜测缩放系数。校验交易日覆盖、每个交易日 48 根完整 K 线、日线开盘锚点和价格范围，并记录跨频率差异。分钟聚合 OHLC 不要求与日线全部相等。
- 只有完整校验及刷新前后日线参考一致性检查通过，才原子替换逻辑路径 `data/cache/byd_002594_5min_training_qfq.parquet`。该文件随工作区纳入同一个发布版本，消费者和新鲜度证据读取同一版本的文件；供应商失败不会将旧文件标记为已更新。新建训练历史默认从 2020 年开始，覆盖模型的 2022—2023 年训练期及特征预热。
- 下载在隔离子进程中执行，默认总时限 900 秒；超时或所有来源失败会让 BYD 刷新失败，并阻止全量发布，不放宽新鲜度门禁。检查结果中的 `provider_attempts`、`watermark` 和 `cross_frequency_audit` 定位问题。

历史 BaoStock 专用研究脚本仍保留用于复现实验，不是例行更新入口。相似走势历史参考库维持每周五收盘后刷新；超过合同 TTL 时可在完整收盘输入已就绪的其他交易日补建，不能使用过期参考库继续发布。跨日任务只允许依据本轮已校验、封存的目标日期补建，实际来源日期必须一致，不能把昨日输入标为今日数据；未封存的请求仍要求当天收盘数据。

## 验证与回归

代码或配置变更后执行：

```bash
PYTHONPATH=src pytest -q
ruff check src tests
```

涉及页面/API 时，至少验证：

```bash
curl --fail http://127.0.0.1:8088/api/health
curl --fail http://127.0.0.1:8088/api/selector/refresh-latest/status
```

提交前确认 `git status --short` 不包含 `.env`、`data/`、`models/` 或 `reports/`。

本地隔离回归、前端测试和提交前检查的统一命令见 [开发、验证与提交](development.md)。
