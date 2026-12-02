# Enterprise Agent — 部门级私有化 AI 问数与企业级 RAG 平台

面向部门内部百人规模内网私有化落地的 Python AI Agent 工程框架。系统聚焦两大核心能力——**MySQL Text-to-SQL（AI 问数）**与 **Qdrant + BGE 企业级 RAG（知识检索与权限隔离）**，并通过 **LangGraph 状态机**实现“先查知识库业务口径 → 再生成 SQL 查数 → Python 统计与图表化输出”的端到端协同。

---

## 1. 技术栈概览

| 层次 | 选型 | 工程职责 |
| --- | --- | --- |
| **Web 与流式服务** | `Python 3.11+` / `FastAPI` / `Pydantic` | 异步 API、网关身份 ACL 解析、SSE 流式事件推送 |
| **Agent 状态机编排** | `LangGraph` (`StateGraph` + `Checkpointer`) | 意图路由、复合链路协同、有界自愈循环、会话状态持久化 |
| **私有化大模型** | `DeepSeek V4.1 Flash` (内网 `vLLM` / `SGLang`) | OpenAI 兼容接口 + Pydantic Schema 强校验与 JSON 修复重试 |
| **向量与重排模型** | `BAAI/bge-m3` & `BAAI/bge-reranker-v2-m3` | Dense + Sparse 双路表示与 Cross-Encoder 精排 |
| **向量数据库** | `Qdrant` | Named Vectors（Dense + Sparse RRF 融合）、Keyword Payload Index 前置权限过滤 |
| **关系数据库** | `MySQL 8.0` (`SQLAlchemy[asyncio]` + `aiomysql`) | 业务只读库（Text-to-SQL）与平台库（同步注册表/会话）物理隔离 |
| **并发与缓存治理** | `Redis` (`redis.asyncio`) | `thread_id` 分布式锁、GPU 并发信号量限流、权限指纹隔离缓存 |
| **SQL 安全解析** | `sqlglot` | MySQL 方言 AST 语法树校验、危险函数拦截与 `LIMIT` 强制封顶 |

---

## 2. 核心架构与状态机流转

```mermaid
flowchart TD
    User["用户请求 (POST /api/v1/chat/stream)"] --> Auth["网关 Header 解析 UserACL (user_id / dept_ids / roles)"]
    Auth --> Cache{"Redis 权限隔离缓存命中?"}
    Cache -->|命中| FastSSE["直接 SSE 返回缓存结果"]
    Cache -->|未命中| Lock["Redis thread_id 分布式锁 + 并发信号量"]
    Lock --> Router["router: 滑动窗口/摘要压缩 + 意图识别"]

    Router -->|rag_only| RAG["rag_retrieve: 条件Query改写 -> Qdrant Pre-filter 混合检索 -> BGE Rerank"]
    Router -->|rag_then_sql| RAG
    Router -->|sql_only| SQLCtx["sql_retrieve_context: Schema检索 + 外键1跳补全 + 阈值Few-shot"]
    Router -->|chitchat| Synth["synthesize: 回答合成 + 原文溯源 + 可折叠SQL"]

    RAG -->|rag_then_sql| SQLCtx
    RAG -->|rag_only| Synth

    SQLCtx --> SQLGen["sql_generate: DeepSeek V4.1 Flash 生成只读 SELECT"]
    SQLGen -->|缺少指标口径且未查RAG| RAG
    SQLGen --> SQLVal["sql_validate: sqlglot AST 静态校验 + 强制 LIMIT"]

    SQLVal -->|校验失败且未达重试上限| SQLGen
    SQLVal -->|校验失败且达到上限| Synth
    SQLVal -->|校验通过| SQLExec["sql_execute: EXPLAIN 防全表扫描 + MySQL 只读超时执行"]

    SQLExec -->|执行报错且未达重试上限| SQLGen
    SQLExec -->|达到上限| Synth
    SQLExec -->|执行成功| SQLPost["sql_postprocess: Python 数值统计 + ECharts JSON"]

    SQLPost --> Synth
    Synth --> Done["SSE 推送并写入权限隔离缓存"]
```

---

## 3. 三大核心工程设计详解

### 3.1 状态机编排与复合任务协同
- **全局状态与有界路由**（[app/graph/state.py](app/graph/state.py)、[app/graph/builder.py](app/graph/builder.py)）：通过 `AgentState` 统一管理对话历史、摘要、意图、RAG 溯源片段、SQL 校验/执行状态与降级原因；`router` 支持 `rag_only`、`sql_only`、`rag_then_sql`、`chitchat` 四条主干路径，并在 `sql_generate` 发现口径缺失时允许受 `max_steps` 约束回补一次 RAG，杜绝死循环。
- **上下文防膨胀治理**（[app/core/context.py](app/core/context.py)）：路由节点执行前通过 `ContextManager.compress_history` 保留最近 `N` 轮原始对话（滑动窗口），并将早期轮次滚动压缩为中文业务摘要；RAG 长片段按字符预算裁剪，大表数据仅把聚合统计与前 `K` 行预览喂给大模型。
- **并发与缓存隔离**（[app/infra/redis_client.py](app/infra/redis_client.py)、[app/api/chat.py](app/api/chat.py)）：
  - 基于 `thread_id` 的 Redis 分布式锁（Lua 安全释放），防止同一会话并发请求覆盖 Checkpoint 状态；
  - 并发信号量保护内网 GPU/vLLM 吞吐；
  - 缓存 Key 绑定 `UserACL.cache_scope_key()` 权限指纹，确保高权限部门的问答结果不会穿透命中给低权限用户。

### 3.2 MySQL Text-to-SQL 精度与安全治理
- **动态 Schema 检索与外键 1 跳补全**（[app/sql/schema_retriever.py](app/sql/schema_retriever.py)）：Qdrant 召回相关表后，通过 `SchemaGraph.expand_one_hop()` 自动补齐外键关联的维表或中间表，避免多表 `JOIN` 缺表；Schema 中内嵌字段枚举说明与默认过滤规则（如 `is_deleted = 0`）。
- **阈值化 Few-shot 召回**：仅注入相似度高于 `SQL_FEWSHOT_THRESHOLD`（默认 `0.72`）的历史标准 SQL 示例，防止低相关示例误导模型。
- **纵深安全防线**（[app/sql/validator.py](app/sql/validator.py)、[app/infra/mysql_client.py](app/infra/mysql_client.py)）：
  1. **静态 AST 校验**：基于 `sqlglot` 解析 MySQL 语法树（无 `sqlglot` 时自动降级内置严格只读校验），仅放行单条 `SELECT`/`UNION`，拦截多语句分号拼接、DML/DDL、`INTO OUTFILE`/`DUMPFILE` 及 `SLEEP()`/`BENCHMARK()` 等危险函数，并自动注入或封顶 `LIMIT`。
  2. **物理隔离与运行时熔断**：业务查数使用独立只读账号与连接池（与平台库隔离）；执行前先跑 `EXPLAIN` 校验预估扫描行数（超阈值直接拒绝并提示缩小范围），会话级设置 `MAX_EXECUTION_TIME` 与 `asyncio.wait_for` 双重超时。
  3. **有界自愈与降级**：校验或执行报错后将错误信息回传 `sql_generate` 自动修复，超过 `SQL_MAX_RETRIES`（默认 `3` 次）后优雅降级返回可用口径信息，而非直接 HTTP 500。
- **Python 侧统计与图表输出**（[app/sql/postprocessor.py](app/sql/postprocessor.py)）：由后端直接计算数值列 `min`/`max`/`sum`/`avg` 并按维度自动生成 ECharts 配置（时间序列 `line`、分类对比 `bar`、小样本占比 `pie`），前端直接渲染图表，避免大模型逐行复述或编造数据。

### 3.3 Qdrant + BGE 企业级 RAG 与权限隔离
- **表结构不切断的父子切分**（[app/rag/ingestion.py](app/rag/ingestion.py)）：`ParentChildChunker` 按 Markdown 标题层级记录路径，将连续 Markdown 表格识别为原子块避免从表格中间切断；小块（Child）用于精准检索，命中后扩展为携带完整上下文的父块（Parent）喂给精排与生成。
- **SHA256 增量同步与权限原地更新**：按 `doc_id` 对比内容 SHA256 哈希，未变更直接跳过；内容更新时先按 `doc_id` 删除 Qdrant 旧 Points 再写入新 Chunks，消除历史脏块；仅权限变更时调用 `set_doc_acl()`（底层 `set_payload`）原地刷新元数据，无需重算向量。
- **条件触发 Query 改写**（[app/rag/query_rewrite.py](app/rag/query_rewrite.py)）：仅当存在历史上下文且当前问题较短或含指代词（如“那高管呢？”）时触发指代消解，并保留 `[rewritten_query, original_query]` 双路检索防止语义漂移。
- **Pre-filtering 权限隔离 + 两阶段检索**（[app/infra/qdrant_store.py](app/infra/qdrant_store.py)、[app/rag/retriever.py](app/rag/retriever.py)）：在 Qdrant 建库时为 `doc_id`、`dept_ids`、`roles`、`owner_id`、`is_public` 建立 Payload 索引；检索阶段通过 `Prefetch(Dense) + Prefetch(Sparse)` + `RRF` 融合，并在图检索**前**强制注入用户 ACL Filter，杜绝“先召回 Top-K 再过滤导致结果为空或越权泄露”；粗排后经 `BAAI/bge-reranker-v2-m3` 精排与阈值过滤，最终附带 `Citation` 原文溯源。

---

## 4. 目录结构

```text
enterprise_agent/
├── pyproject.toml                   # Python 依赖与 Ruff 配置
├── .env.example                     # mock / prod 环境变量模板
├── docker-compose.yml               # Qdrant + Redis + 业务/平台 MySQL 本地栈
├── README.md
├── app/
│   ├── main.py                      # FastAPI 应用入口与生命周期 (/healthz)
│   ├── api/
│   │   ├── deps.py                  # DI 容器 (APP_MODE=mock/prod) & Header ACL 解析
│   │   ├── chat.py                  # /api/v1/chat/stream (SSE) & 会话状态查询
│   │   └── knowledge.py             # /api/v1/knowledge/ingest & ACL 原地更新
│   ├── core/
│   │   ├── config.py                # AppSettings 强类型配置
│   │   ├── schemas.py               # UserACL, Citation, TableSchema, ChartSpec, SSEEvent
│   │   ├── interfaces.py            # Protocol 抽象接口（依赖倒置）
│   │   └── context.py               # 滑动窗口 + 滚动摘要压缩 + 上下文裁剪
│   ├── infra/
│   │   ├── llm.py                   # DeepSeek V4.1 Flash 适配器（Pydantic JSON 修复重试）
│   │   ├── bge.py                   # BAAI/bge-m3 向量 & bge-reranker-v2-m3 客户端
│   │   ├── qdrant_store.py          # Qdrant Dense+Sparse RRF & Payload Pre-filter
│   │   ├── mysql_client.py          # 业务只读 MySQL & 平台 MySQL 物理隔离
│   │   ├── redis_client.py          # thread_id 锁、并发控制、权限隔离缓存
│   │   ├── checkpointer.py          # LangGraph Checkpointer 工厂
│   │   └── mocks.py                 # 零外部依赖本地 Mock 适配器
│   ├── rag/
│   │   ├── ingestion.py             # 父子切分 & SHA256 增量同步
│   │   ├── query_rewrite.py         # 条件指代改写 + 双路检索
│   │   └── retriever.py             # 混合检索 + Small-to-Big + Rerank + 溯源
│   ├── sql/
│   │   ├── schema_retriever.py      # Schema 召回 + 1 跳 FK 补全 + Few-shot
│   │   ├── validator.py             # sqlglot AST 只读校验 & LIMIT 注入
│   │   └── postprocessor.py         # Python 数值汇总 & ECharts 图表生成
│   └── graph/
│       ├── state.py                 # AgentState 定义
│       ├── builder.py               # StateGraph 编排与条件边
│       └── nodes/                   # router / rag_node / sql_nodes / synthesize
└── tests/
    ├── test_sql_validator.py        # SQL AST 安全拦截与 LIMIT 改写单测
    ├── test_rag_pipeline.py         # 父子切分、增量去重、ACL 隔离与改写单测
    └── test_graph_workflow.py       # 复合流程、SQL 自愈重试、SSE 接口端到端测试
```

---

## 5. 快速启动

### 方式一：零外部依赖体验模式（`APP_MODE=mock`）

项目通过 `Protocol` 接口解耦了基础设施依赖，默认 `APP_MODE=mock` 即可在无 GPU / Qdrant / MySQL / Redis 的环境下完整跑通 LangGraph 编排、RAG 权限过滤、Text-to-SQL 自愈与 FastAPI SSE 流式接口（最低仅需 `fastapi`、`pydantic`、`langgraph`、`httpx`）：

```bash
# 1. 运行全部自动化测试
python -m unittest discover -s tests -v

# 2. 启动本地 API 服务
uvicorn app.main:app --reload --port 8000
```

### 方式二：内网私有化生产模式（`APP_MODE=prod`）

```bash
# 1. 安装完整生产依赖
uv sync

# 2. 启动基础中间件（Qdrant / Redis / 业务库 / 平台库）
docker compose up -d

# 3. 配置内网模型与数据库连接
cp .env.example .env
# 编辑 .env：设置 APP_MODE=prod，填入 DeepSeek V4.1 Flash (vLLM)、BGE 服务、Qdrant、MySQL 与 Redis 地址

# 4. 启动服务（startup 会自动初始化 Qdrant 集合/Payload 索引与平台同步表）
APP_MODE=prod uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## 6. 核心 API 接口说明

> 所有对话接口通过网关透传的请求头解析调用方权限：`X-User-Id`、`X-Dept-Ids`（逗号分隔）、`X-Roles`（逗号分隔）。

### 6.1 健康检查
- `GET /healthz`：返回当前运行模式（`mock` / `prod`）与默认模型名称。

### 6.2 流式对话接口（SSE）
- `POST /api/v1/chat/stream`

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -H "X-User-Id: u100" \
  -H "X-Dept-Ids: dept_a" \
  -H "X-Roles: employee" \
  -d '{
    "thread_id": "session-001",
    "query": "先查一下有效GMV口径，再统计各部门有效GMV总额",
    "stream": true
  }'
```

SSE 返回事件类型：
- `event: status`：当前执行节点与进度提示（如 `router`、`rag_retrieve`、`sql_validate`、`sql_execute`）。
- `event: citations`：RAG 命中的授权文档列表（`doc_id`、`doc_name`、`section`、`score`、`snippet`、`source_url`）。
- `event: sql`：经 `sqlglot` 安全校验并规范化后的只读 SQL。
- `event: chart`：Python 后处理生成的 ECharts 配置对象（`chart_type`、`title`、`echarts_option`）。
- `event: answer`：最终聚合回答正文（含降级说明 `degraded_reason` 字段）。
- `event: done` / `event: error`：流结束标识或异常信息。

### 6.3 会话状态查询
- `GET /api/v1/chat/{thread_id}/state`：读取 LangGraph Checkpointer 持久化快照摘要（当前意图、摘要、消息数、已校验 SQL、引用数）。

### 6.4 知识库增量入库与 ACL 原地更新
- `POST /api/v1/knowledge/ingest`：触发文档解析、父子切分、SHA256 去重与 Qdrant 向量同步。
- `PATCH /api/v1/knowledge/{doc_id}/acl`：仅更新文档 `dept_ids` / `roles` / `owner_id` / `is_public` 权限标签，不触发重新向量化。

---

## 7. 自动化测试与后续演进

```bash
python -m unittest discover -s tests -v
```

当前测试集覆盖：
- **SQL 安全治理**：`SELECT` 放行与 `LIMIT` 自动注入/封顶、DML/DDL 拦截、分号多语句注入拦截、`INTO OUTFILE` 与 `SLEEP()` 拦截、注释剥离。
- **RAG 全链路**：Markdown 表格防切断、SHA256 增量跳过、ACL 原地刷新、Pre-filter 越权拦截、条件指代改写。
- **StateGraph 与 API**：`rag_then_sql` 复合协同、SQL 执行报错自愈重试、`FastAPI` `/healthz` 与 `/api/v1/chat/stream` SSE 输出及状态读取。

**推荐后续生产演进项**（完整上线改造清单与验收 Checklist 见 [docs/DEPLOYMENT_ROADMAP.md](docs/DEPLOYMENT_ROADMAP.md)）：
1. 在 [app/infra/checkpointer.py](app/infra/checkpointer.py) 中接入 `langgraph-checkpoint-mysql`（`AsyncMySQLSaver`），替换开发占位包装以实现跨实例 Checkpoint 持久化。
2. 接入 `Langfuse` / OpenTelemetry 记录各节点耗时与 Token 开销，并沉淀 Badcase 构建离线回归评测集（SQL 执行准确率 + RAG Recall@K）。
3. 针对 PDF/Word 复杂版面解析，在 [app/rag/ingestion.py](app/rag/ingestion.py) 的 `DocumentParser` 中接入 `PyMuPDF` / `MinerU` 与独立异步文档处理 Worker。
