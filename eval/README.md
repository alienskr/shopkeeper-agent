# 评测标注集

标注数据在 [questions.yaml](questions.yaml)，纯 YAML 列表，不要在里面写说明文字——`yaml.safe_load` 会把说明当成数据解析。

## 标注约定

**1. `gold_columns` 必须包含 join 键。**

`merge_retrieved_info` 会按表自动补齐主外键，这是设计好的行为。只标业务字段会让主外键兜底被算成误召回，召回精度直接失真。

**2. `gold_result` 比为 SQL 字符串更重要。**

同一意图可以写出多条等价 SQL。比对时列名和行序都不参与，只比值。

**3. `difficulty` 和 `stage` 是归因维度。**

出问题时要能定位到「多表 join 这组掉了」，而不是笼统的「整体掉了 5 个点」。

- `difficulty`：`single` 单表 / `multi` 多表
- `stage`：`metric` 指标口径 / `dimension` 维度分组 / `value` 值域匹配 / `time` 时间解析

**4. 负样本用 `expect: refuse`。**

问知识库里没有的表或指标时，正确行为是明确告知无法回答。这类样本不参与召回率和准确率聚合，单独统计「拒绝率」。

## 样本结构

```yaml
- id: q01                          # 唯一标识，用于 --ids 过滤
  question: 华北地区的销售总额是多少   # 用户原始问法
  expect: answer                  # answer 正样本 / refuse 负样本
  difficulty: multi               # single / multi
  stage: metric                   # metric / dimension / value / time
  gold_tables: [fact_order, dim_region]      # 必需的候选表
  gold_columns:                              # 必需的召回字段，含 join 键
    - fact_order.order_amount
    - fact_order.region_id
    - dim_region.region_name
    - dim_region.region_id
  gold_sql: |                     # 仅供人工复核，不参与自动比对
    select sum(o.order_amount)
    from fact_order o
    join dim_region r on o.region_id = r.region_id
    where r.region_name = '华北'
  gold_result:                    # 自动比对的对象，列名不参与
    - { v: 41099.5 }
```

## 规模与覆盖

| 分组 | 条数 |
| --- | --- |
| 正样本 | 19 |
| 负样本 | 2 |
| 合计 | 21 |

覆盖全部 5 张表、2 个指标（GMV / AOV）、`region_name` / `member_level` / `brand` / `province` / `gender` / `category` 等 `sync: true` 字段。

按照第 44 项的三阶段规划，这是「起步」阶段（20 条左右）：目的是把评测脚本自身跑通、把度量口径定死。后续扩到 50 条时，优先补边界时间（跨年、跨季度）和同义问法。

## 金标结果怎么来的

全部由 `gold_sql` 在数仓上实际执行得到，不是手算。

```bash
docker exec -i mysql mysql --default-character-set=utf8mb4 -udidilili -pdili123 -D dw < /tmp/gold.sql
```

数据范围：`fact_order` 115 行，`dim_date` 2025-01-01 至 2025-03-31。所以问 2024 年的数据会返回 NULL，这属于数据切片为空，不是链路错误，没有作为评测样本。

**金标必须写精确值，不要为了好看加 `ROUND`。** 第一版把 AOV 标成 `2427.47`（`ROUND(AVG(...),2)` 的结果），而链路返回 `2427.473913043478`，相对误差 1.6e-6 超过容差，两条本来正确的样本被判失败。

**同一语义有多种合法写法时，写成列表表示「任一即可」。**

```yaml
gold_result:
  - { name: [1, "2025-01", "2025年1月"], v: 109030.5 }
```

月份是整数 `1` 还是 `'2025-01'`，不影响算得对不对。只认一种写法，评测衡量的是模型的格式偏好。

## 度量口径

三个数字各自回答不同问题，看的时候要一起看。

| 度量 | 采集位置 | 含义 |
| --- | --- | --- |
| 字段召回率 | `candidate_table_infos` | 进 filter 之前的候选池命中金标字段的比例 |
| 纯向量召回率 | `retrieved_column_infos` | 只算 `recall_column` 的输出，不含主外键兜底 |
| 表召回率 | `candidate_table_infos` | 候选表命中金标表的比例 |
| 字段召回精度 | `candidate_table_infos` | 候选池里有多少是金标字段，噪声指标 |
| 执行准确率 | `run_sql` 结果 vs `gold_result` | 端到端是否真的答对 |
| 拒绝率 | 负样本 | 知识库里没有的东西是否正确拒绝 |

**字段召回率必须用 `candidate_table_infos`，不能用 `retrieved_column_infos`。**

`merge_retrieved_info` 会按表自动补齐主外键，join 键出现在 `gold_columns` 里但不在 `recall_column` 的输出里。第一版用 `retrieved_column_infos` 算，召回率被系统性低估到 84%，修正后是 95.2%。差的那 11 个点全是 join 键兜底的功劳。

两个召回率同时看才能定位瓶颈：「纯向量召回率」低说明关键词扩展或阈值有问题；「纯向量召回率」高但「字段召回率」低说明主外键兜底失效。

**精度低不代表差。** 召回阶段宁多勿少，精度 0.28 意味着进 filter 的字段里有七成噪声，这是 `filter_table` 存在的理由。漏召回是上限问题，噪声只是成本问题。

## 分层评测

全链路一次要调 5-6 次 LLM，21 条跑 8 分钟。改一行代码等 8 分钟看结果，实际结果就是攒一堆改动再跑一次，那时哪个改动导致的问题已经分不清。

按层切：

| 层 | 脚本 | 跑什么 | 耗时 |
| --- | --- | --- | --- |
| L1 仓储 | `l1_run.py` | 固定输入，断言 `search` 返回的 top-k | 秒级 |
| L3 全链路 | `run.py` | `graph.astream` 完整跑，比 `gold_result` | 分钟级 |

L2 节点层（固定 State 输入断言节点输出）尚未实现。

## L1 仓储层

```bash
PYTHONPATH=. python eval/l1_run.py                  # 全部
PYTHONPATH=. python eval/l1_run.py --no-samples     # 不连数仓，只跑配置和手工用例
PYTHONPATH=. python eval/l1_run.py --threshold 0.5  # 指定阈值
PYTHONPATH=. python eval/l1_run.py --kind value     # 只跑某一类
```

用例从 `conf/meta_config.yaml` 和数仓取值自动派生，配置改了别名用例自动跟着变。

### 两类用例要分开看

**自证式用例（`name` / `alias` / `sample`）—— 分数恒为 1.0。**

字段向量点是 name / alias / desc 三份文本分别 embedding 的。用 alias 去搜，命中的就是这个 alias 点，余弦相似度是 1.000。实测 54 条 alias 用例 top1 分数全部为 1.000。

这类用例**不构成召回质量证据**。它的价值在另外两处：

- 链路完整性：改了 embedding 模型、向量维度、payload 结构之后失败了，说明写入或读取坏了
- 集合完整性：某个 alias 在 Qdrant 里没有对应的点（构建漏了），用例会失败

**真召回用例（`handwritten`）—— 分数在 0.6-0.94 浮动。**

查询词不在任何 alias 里，考的是向量语义。这才是召回率。失败不阻断退出码，因为它衡量的是别名覆盖面，不是链路 bug。

### 首次运行结果

| 分组 | 用例数 | 通过 | 通过率 |
| --- | --- | --- | --- |
| name（自证） | 26 | 26 | 100% |
| alias（自证） | 54 | 54 | 100% |
| sample（自证） | 25 | 25 | 100% |
| handwritten（真召回） | 21 | 17 | **81.0%** |

4 条失败：

| 问法 | 期望 | 实际 |
| --- | --- | --- |
| 一共花了多少钱 | `fact_order.order_amount` | 无召回，低于 0.6 阈值 |
| 谁买的最多 | `dim_customer.customer_name` | 只召回 `order_quantity` |
| 哪个月的销量最高 | `dim_date.month` | 只召回 `order_quantity` |
| 今年的数据 | `dim_date.year` | 只召回 `order_quantity` / `order_amount` |

`order_quantity` 在多个问法里过度抢位，这是向量区分度问题，不是 L1 的 bug。

### 阈值扫描

`--threshold` 参数可以直接做第 46 项的阈值决策：

| threshold | 真召回率 | 平均候选字段数 |
| --- | --- | --- |
| 0.4 | 95.2% | 9.1 |
| 0.5 | 90.5% | 7.7 |
| 0.6（当前） | 81.0% | 4.9 |
| 0.7 | 42.9% | 2.7 |

两个数字要一起看：召回率涨了但候选池也涨，`filter_table` 的负担随之增加。当前 0.6 明显偏严。

### 检索结果密度

报告最后一行的 `平均返回 X 个 point，去重后 Y 个字段`。比例约 2.1，意思是 `limit=20` 实际只能覆盖约 9 个不同字段——一个字段占 2 个名额（name/alias/desc 中文本不同的那几个）。

`limit` 的有效覆盖率比字面值低一半，第 46 项扫 `limit` 时要用这个数换算。

## 偶发失败

模型服务端会偶发 `The request body did not arrive in time`，表现为某条样本的多个节点同时报 400。这是服务端断流，不是链路 bug。`run.py` 对这类错误自动重试一次，重试时重开 session（失败那次的连接事务状态已不可用）。

重试只覆盖网络和服务端错误，业务错误（配置错、SQL 报错）不重试——重试也不会变，只是浪费调用次数。

## 失败样本回流（第 50 项）

标注集一次做完会过期：线上问法漂移、新表加进来、旧样本失去代表性。

`eval/extract_failures.py` 从日志里捞出答错的请求，整理成待确认的标注条目。

```bash
python eval/extract_failures.py logs/app.log
python eval/extract_failures.py logs/app.log --include-degraded
python eval/extract_failures.py logs/app.log --out eval/pending.yaml
```

输出：

```
总请求 128 次，失败/降级 9 次，去重后 6 个不同问题

次数    原因                            问题
2     结果合理性校验未通过：查询结果为空值          上个月卖了多少件
1     召回失败: column 降级                 各仓库的库存
```

### 判定失败靠 `[outcome]`，不靠猜

`success=0` 是唯一权威的失败记录。不能靠「有没有 `[exec] rows=`」推断——降级、安全审计拒绝、重试耗尽这些路径都不产生 `rows`，会被漏掉。

`--include-degraded` 把 `success=1 degraded=1` 也算进来。这类最危险：用户拿到了结果，但结果是在残缺上下文里生成的，用户不会报错。

### 按 query 文本去重

完全相同的问法只留一条，`ref_hits` 记出现次数。次数高说明是稳定缺陷不是偶发，优先处理。

不做语义聚类：同义问法的归并留到人工确认阶段。脚本只负责把重复项合并，别让待确认列表被同一个问题塞满。

### 人工确认后怎么合并

`--out` 生成的 YAML 每条都带 `ref_*` 三个参考字段：

| 字段 | 用途 |
| --- | --- |
| `ref_hits` | 出现次数 |
| `ref_failure` | 失败原因 |
| `ref_sql` | 当时生成的 SQL |

流程：

1. 补全 `gold_tables` / `gold_columns` / `gold_result`（在数仓上跑正确 SQL 取真值）
2. 删掉三个 `ref_*` 字段——评测不需要，`questions.yaml` 里也不该有
3. 合并进 `eval/questions.yaml`
4. 跑 `eval/run.py --ids <新 id>` 确认这条样本本身是合法的

第 4 步不能省：新样本自己写错了，会把原本通过的链路判成失败。

### 还没做的一半

清单说「先做到新失败样本能加进标注集，再做到加了之后自动跑评测」。目前是第一段。

不做自动评测的理由：「加了之后自动跑」需要和 CI 结合，而评测依赖 Qdrant + embedding 服务（见第 49 节）。目前跑一次全量要 8 分钟，加到每次回流上成本不划算。人工在合并后跑一次 `--ids` 验证够用。
## SQL 结构断言（第 43 项）

`gold_result` 比的是「答对没有」，`gold_sql_pattern` 比的是「用什么算的」。两层都要，因为能抓到不同的错。

### 为什么不能只看结果

AOV 的 `type` 从 `avg` 误配成 `sum`，大部分时间切片下结果差得很远，结果比对能抓。但如果是「漏了一个固定过滤条件」这类错误，某个切片上数据差异可能很小，结果比对就放过了。**结果对不代表口径对。**

反过来，SQL 里有 `AVG(order_amount)` 但 WHERE 写错，结构断言通过而结果错。两个都是必要条件。

### 样本字段

```yaml
- id: q03
  question: 客单价是多少
  metric: AOV                       # 归属指标，用于按指标聚合
  gold_sql_pattern:                 # 必须出现，全部命中才算通过
    - 'AVG\s*\(\s*(?:\w+\.)?order_amount\s*\)'
  forbidden_sql_pattern:            # 禁止出现，命中任何一个就失败
    - 'SUM\s*\(\s*(?:\w+\.)?order_amount\s*\)'
    - 'AVG\s*\(\s*(?:\w+\.)?order_quantity\s*\)'
```

三条全配的样本才会参与结构统计，没配的记为「-」。

### 匹配前会做归一化

`sql_pattern.normalize_sql` 去掉注释、反引号，压缩空白。所以下面这些都能正确匹配：

```
SELECT SUM(order_amount) FROM t
SELECT SUM(o.order_amount) FROM fact_order o
SELECT SUM(`o`.`order_amount`) FROM fact_order o
SELECT SUM(
  order_amount
) FROM fact_order
```

注释里的 `-- SUM(order_amount)` 不算数，避免模型把说明写进注释就骗过断言。

### 按指标统计

报告里有「按指标统计」一表：

```
指标      样本    结果通过      结构通过      结果对结构错
AOV     4     4/4       4/4       0
GMV     4     4/4       4/4       0
```

**「结果对结构错」是最危险的一列。** 模型碰巧算对了数字但用错了字段或聚合，换个时间切片就会错，而单看结果完全看不出来。这一列非零就要优先查。

第 43 项要求的「每个指标至少 3 条」就体现在这里：只看整体准确率，一个指标全挂但其它样本全对时数字还很好看。
## 门禁（第 49 项）

`eval/gate.py` 把 L1 变成提交前门禁：跑一遍，和 `eval/baseline.json` 比，退步就非 0 退出。

```bash
PYTHONPATH=. python eval/gate.py            # 跑门禁
PYTHONPATH=. python eval/gate.py --update   # 把当前结果存为新基线
```

已经挂在 `.pre-commit-config.yaml` 里，改 `app/`、`conf/`、`prompts/`、`eval/` 下任何文件时自动触发。

### 基线和代码版本绑定

`eval/baseline.json` 入库，存四样：

| 字段 | 作用 |
| --- | --- |
| `summary` | 五个指标快照 |
| `config_hash` | `meta_config.yaml` 的 sha256 前 12 位 |
| `threshold` / `limit` | 检索参数，参数不同则基线不可比 |
| `commit` | 建立基线时的 git commit 短 hash |

存 `config_hash` 是因为配置改动比代码改动隐蔽：改个别名、把某个字段的 `sync` 关掉、改指标依赖字段，都会直接影响召回，而代码一行没动。配置变了门禁不会直接阻断，但会明确提示「召回率变化可能来自配置改动」。

### 三条门禁规则

| 指标 | 阈值 | 动作 |
| --- | --- | --- |
| 自证式用例通过率（name/alias/sample） | 任何下降 | **阻断**，写入或读取链路坏了 |
| 真召回率（handwritten） | 下降 > 3% | **阻断**（配置没变时）；配置变了只告警 |
| 平均候选字段数 | 涨 > 30% | 告警，可能是噪声变多 |

### 只跑 L1，不跑 L3

L1 秒级、不调 LLM、可复现，适合每次提交跑。L3 要 8 分钟且有随机性，不适合做硬门禁——它的结果靠手动跑 `run.py` 记录。

门禁也只跑字段和指标用例，跳过取值用例：后者要连 MySQL 数仓，而数仓数据变动和代码质量无关。

### 依赖服务不可达时跳过

L1 需要 Qdrant（6333）和 embedding（8081）。`gate.py` 先做 TCP 探活，不可达就打印提示并返回 0，不阻断提交。

这个取舍有代价：服务没起的时候门禁形同虚设。但替代方案是「每次提交都强制起 Docker」，实际结果是大家用 `--no-verify` 绕过——那样门禁连在的时候都不在了。

提示文案里给了启动命令：

```
⚠ 门禁跳过：Qdrant 或 embedding 服务不可达
  原因：Qdrant（localhost:6333）不可达：...
  启动依赖后重跑：cd docker && docker compose up -d qdrant embedding
```

### 当前基线

```
真召回率 90.5%，平均候选 7.3 个字段，config_hash bf6e7f2fa5a0
```

和 L1 单独跑（0.6 阈值下 81%）不一样，因为门禁用的是配置里的 0.5。
## 采集点与线上复盘

评测脚本挂在图旁边，用 `stream_mode="values"` 直接读 State。线上服务没有这个进程，能查的只有日志。两边如果各自拼字符串，口径会漂移——评测算 merge 之后、filter 之前的字段集合，日志记 `recall_column` 的原始输出，数字对不上还没人发现。

[app/agent/eval_trace.py](../app/agent/eval_trace.py) 把采集位置定在一处，评测和日志取同一份数据：

```python
log_recall("column", ids)          # 各召回节点返回前
log_merged(columns, tables)        # merge 之后、filter 之前。召回率口径就定在这里
log_exec(len(result))              # run_sql 之后
```

采集点分两类：

**链路指标**（第 45 项）—— 回答「召回得好不好」：

```python
log_recall("column", ids)          # 各召回节点返回前
log_merged(columns, tables)        # merge 之后、filter 之前。召回率口径定在这里
log_exec(len(result))              # run_sql 之后
```

**请求归档**（第 50 项）—— 回答「这句话答错了，值不值得加进标注集」：

```python
log_request(query)                 # extract_keywords，整条链路最早能拿到原始问题的位置
log_sql(sql, "generate")           # generate_sql / correct_sql，stage 区分首次生成和校正
log_outcome(success, degraded, failure)   # run_sql 的每条出口路径
```

输出格式是 kv 形式，能被 grep 和正则直接解析：

```
[request] query=华北地区的销售总额是多少
[recall] stage=column count=11 ids=dim_date.date_id,dim_date.month,...
[recall] stage=merged columns=14 tables=3 column_ids=... table_names=...
[sql] stage=generate text=SELECT SUM(order_amount) AS 销售总额 FROM fact_order ...
[exec] rows=1
[outcome] success=1 degraded=0 reason=-
```

全部 INFO 级。用 DEBUG 的话线上默认看不到，复盘时就没数据了。

**从线上日志算度量：**

```bash
python eval/parse_log.py logs/app.log
python eval/parse_log.py logs/app.log --questions eval/questions.yaml   # 额外算召回率
```

`parse_log.py` 不依赖 `[request]` 行，只用召回阶段的 `[recall]` 数据，所以 `--questions` 只能按「命中字段重叠」反推样本。这套匹配有三条约束防止乱配：金标字段 ≤2 的样本不参与（1 个字段的样本命中就 100%，任何日志都能配上）、和次高候选拉不开差距时判为不唯一、重叠率低于 50% 时不匹配。

（`[request]` 行确实记了原始问题，但 `parse_log.py` 是为「算召回指标」写的，不需要它。要按问题归类请用下一节的 `extract_failures.py`。）

匹配失败会明确打「未匹配」，不要拿它算平均值。需要精确评测用 `run.py`，它直接拿 `gold_columns` 比对。

