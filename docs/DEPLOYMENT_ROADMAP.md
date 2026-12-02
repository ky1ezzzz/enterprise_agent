# 生产部署方案与上线差距清单（Deployment Roadmap）

## 1. 文档目标与当前基线

当前仓库已构建完成面向部门级私有化 AI Agent（**仅保留 MySQL Text-to-SQL AI 问数 + Qdrant & BGE 企业级 RAG**）的核心代码框架、依赖倒置接口、LangGraph 状态机编排以及 `APP_MODE=mock` 下的 13 项自动化测试闭环。

本文档明确从**“本地可运行工程骨架”**推进到**“部门内网 ~100 人生产稳定上线”**所需的全部工程补齐项、配置规范、安全红线与分阶段验收清单。

---

## 2. 现状与生产差距总览

| 模块 / 能力 | 当前文件 | 当前状态 | 生产上线缺口 | 优先级 |
| --- | --- | --- | --- | --- |
| 私有化 LLM 适配 | [`app/infra/llm.py`](../app/infra/llm.py) | 已实现 OpenAI 兼容客户端与 JSON 修复重试 | 需实测内网 vLLM/SGLang 对 `response_format` 的支持度 | **P0** |
| BGE 向量与重排 | [`app/infra/bge.py`](../app/infra/bge.py) | 已实现 HTTP 异步调用与批处理 | 需按实际推理框架（TEI / Xinference / 自建 FastAPI）对齐报文格式 | **P0** |
| 会话 Checkpointer | [`app/infra/checkpointer.py`](../app/infra/checkpointer.py) | `MySQLCheckpointerAdapter` 目前继承内存 `MemorySaver` | 进程重启或开多 Worker 会丢状态，需接入真实 DB 持久化 | **P0** |
| Schema 与 Few-shot | [`app/sql/schema_retriever.py`](../app/sql/schema_retriever.py) | 含示例表硬编码 `default_department_graph()` | 缺少从业务库 `INFORMATION_SCHEMA` 与 Few-shot 库同步 Qdrant 脚本 | **P0** |
| 文档解析与入库 | [`app/rag/ingestion.py`](../app/rag/ingestion.py) | 支持 Markdown/纯文本及表格不切断父子切分 | 缺少 PDF/Word 解析与文件上传接口，重解析需独立队列/进程池 | **P0** |
| 业务库只读安全 & 容器 | [`docker-compose.yml`](../docker-compose.yml) | 仅含中间件编排，`agent_ro` 在镜像默认库有写权 | 需补应用 `Dockerfile`；生产由 DBA 授严格只读从库 `SELECT` 权限 | **P0** |
| 身份鉴权与防越权 | [`app/api/deps.py`](../app/api/deps.py) | 明文读取 `X-User-Id` / `X-Dept-Ids` / `X-Roles` | 必须接入企业 SSO/JWT 验签或可信网关签名校验 | **P1** |
| 真流式输出与缓存 | [`app/api/chat.py`](../app/api/chat.py) | 节点级 SSE 推送；缓存 Key 未区分多轮指代 | `synthesize` 改为 Token 级 `stream=True`；多轮问句跳过单轮缓存 | **P1** |
| 审计日志与探针 | [`app/infra/mysql_client.py`](../app/infra/mysql_client.py) / [`app/main.py`](../app/main.py) | 仅建了同步表；`/healthz` 为静态返回 | 需落库 `agent_audit_logs`、接入 Langfuse Trace、拆 `/livez` & `/readyz` | **P1** |
| 前端 / 企业 IM 入口 | — | 当前仅提供后端 FastAPI SSE 接口 | 需对接 Web 前端或飞书/钉钉/企微机器人消费 SSE 与 ECharts | **P1** |
| 跨进程限流与反代 | [`app/infra/redis_client.py`](../app/infra/redis_client.py) | 并发控制使用单进程 `asyncio.Semaphore` | 多 Worker 下需改 Redis 分布式信号量；Nginx 需关闭 SSE 缓冲 | **P2** |
| 离线 Eval 回归集 | [`tests/`](../tests/) | 覆盖 13 条单测与 Mock 端到端链路 | 需沉淀真实业务 SQL/RAG 评测集并接入发版前回归门禁 | **P2** |

---

## 3. P0 — 上线阻断项（必须完成）

### 3.1 私有化模型服务部署与协议对齐
1. **DeepSeek V4.1 Flash（vLLM / SGLang）**：
   - 启动建议开启 `enable-prefix-caching`（加速长 System Prompt + Schema 复用）并合理配置 `max-num-seqs` 控制显存队列。
   - 在 [`app/infra/llm.py`](../app/infra/llm.py) 中实测 `response_format={"type": "json_object"}` 是否被内网推理引擎正确支持；若不兼容，需切换为引擎的 `guided_json` 参数或移除 `response_format` 并依赖现有的 `_extract_json_text()` + 修复重试循环。
2. **BAAI/bge-m3 与 BAAI/bge-reranker-v2-m3**：
   - 在 [`app/infra/bge.py`](../app/infra/bge.py) 中对照实际部署服务（如 HuggingFace TEI、Xinference 或基于 `FlagEmbedding` 封装的推理服务）核对请求字段（`inputs` vs `input`）和稀疏向量返回结构（确保返回 `bge-m3` 真实 lexical weights，而非降级到字符 bigram）。

### 3.2 LangGraph Checkpointer 真实持久化
- [`app/infra/checkpointer.py`](../app/infra/checkpointer.py) 中的 `MySQLCheckpointerAdapter` 当前仅作为占位类继承 `MemorySaver`。
- **改造要求**：在 `pyproject.toml` 中引入 `langgraph-checkpoint-mysql`（或基于平台 MySQL / Redis 自研异步 Saver），在 `startup()` 阶段初始化连接池与 Checkpoint 表结构，确保**服务重启不丢上下文**且支持多 Worker 水平扩展。

### 3.3 业务 Schema、外键血缘与 Few-shot 灌库方案
- 替换 [`app/sql/schema_retriever.py`](../app/sql/schema_retriever.py) 中的 `SchemaGraph.default_department_graph()` 硬编码示例表。
- **落地步骤**：
  1. 编写离线初始化脚本 `scripts/sync_sql_metadata.py`：读取业务只读库 `INFORMATION_SCHEMA.TABLES` / `COLUMNS` / `KEY_COLUMN_USAGE`，并合并业务同学整理的 YAML/JSON（表中文别名、枚举值字典、默认过滤条件如 `is_deleted = 0`、逻辑外键关联）。
  2. 调用 `BAAI/bge-m3` 向量化后写入 Qdrant `sql_schemas` 集合；同步加载完整外键图供 `SchemaGraph` 启动时加载。
  3. 整理 30~50 条高频且经业务核验的标准 SQL 写入 `sql_fewshots` 集合。

### 3.4 真实文档解析器与异步 Worker 剥离
- 扩展 [`app/rag/ingestion.py`](../app/rag/ingestion.py) 的 `DocumentParser`：
  - PDF（含跨页与复杂表格）：接入 `PyMuPDF` + `pdfplumber` 或内网部署 `MinerU`，将表格还原为标准 Markdown 表格后再交给 `ParentChildChunker`。
  - Word（`.docx`）：接入 `python-docx` 按段落与表格顺序提取。
- [`app/api/knowledge.py`](../app/api/knowledge.py) 新增 `UploadFile` 上传入口，大文件解析放入 `ProcessPoolExecutor` 或独立同步 Worker，避免阻塞 FastAPI 主事件循环。

### 3.5 容器化部署与业务库严格只读授权
1. **补齐应用 `Dockerfile`**（基于 `python:3.11-slim` + `uv sync --frozen --no-dev`），并在 [`docker-compose.yml`](../docker-compose.yml) 中增加 `agent-api` 服务。
2. **业务 MySQL 只读账号红线**：开发环境 MySQL 镜像的 `MYSQL_USER` 默认拥有目标库全部权限；**生产环境必须由 DBA 对业务从库单独执行最小权限授权**：

```sql
CREATE USER 'agent_ro'@'10.0.%' IDENTIFIED BY '<strong_password>';
GRANT SELECT ON biz_analytics.dwd_orders TO 'agent_ro'@'10.0.%';
GRANT SELECT ON biz_analytics.dim_departments TO 'agent_ro'@'10.0.%';
GRANT SELECT ON biz_analytics.dwd_order_refunds TO 'agent_ro'@'10.0.%';
-- 严禁授予 INSERT / UPDATE / DELETE / DROP / FILE / SUPER 权限
FLUSH PRIVILEGES;
```

---

## 4. P1 — 百人正式上线必备（安全与体验）

### 4.1 真实身份鉴权（阻断 Header 伪造越权）
- 当前 [`app/api/deps.py`](../app/api/deps.py) 直接信任 `X-User-Id`、`X-Dept-Ids`、`X-Roles` 请求头。
- **改造方案**（二选一）：
  1. **网关验签模式**：服务仅监听内网回环/私有网段，强制校验统一 API 网关下发的 HMAC/RSA 内部签名 Token。
  2. **应用层 JWT/SSO 校验**：接入公司 OIDC / 飞书 / 钉钉登录态，FastAPI 依赖项直接从已验签 JWT Payload 解析 `user_id`、`dept_ids`、`roles`。

### 4.2 真 Token 级流式输出与缓存防串味
- **TTFT 优化**：当前 [`app/api/chat.py`](../app/api/chat.py) 在 `synthesize` 节点完成后一次性发出 `event: answer`。需改为在最终回答生成阶段直接流式读取 DeepSeek `stream=True` 的 `delta` 文本，实时推送 SSE `event: delta`（降低百人并发下首字等待体感）。
- **缓存边界加固**：
  1. 若当前 `messages` 存在多轮历史或 Query 触发了指代改写，**跳过单轮问答缓存**，避免把带上下文的局部回答误命中给无上下文请求。
  2. 在 `cache_key` 中加入 `kb_version`（每次 `/api/v1/knowledge/ingest` 或 ACL 更新成功后在 Redis 中 `INCR agent:kb_version`），确保制度更新后旧缓存立即失效。

### 4.3 审计日志、全链路可观测性与健康探针
1. **Platform MySQL 审计表**（在 [`app/infra/mysql_client.py`](../app/infra/mysql_client.py) 的 `PlatformMySQL.ensure_tables()` 中补齐）：

```sql
CREATE TABLE IF NOT EXISTS agent_audit_logs (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    trace_id VARCHAR(64) NOT NULL,
    thread_id VARCHAR(128) NOT NULL,
    user_id VARCHAR(64) NOT NULL,
    intent VARCHAR(32) NOT NULL,
    query_text TEXT NOT NULL,
    validated_sql TEXT NULL,
    citation_doc_ids JSON NULL,
    sql_retry_count INT DEFAULT 0,
    degraded_reason VARCHAR(512) DEFAULT '',
    latency_ms INT DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_user_time (user_id, created_at),
    INDEX idx_thread (thread_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
```

2. **Trace 监控**：在各 Graph Node 与模型客户端接入私有化 `Langfuse`（或 OpenTelemetry），按环节拆分耗时（Router / RAG / Rerank / SQL Gen / MySQL Exec / Synthesize）。
3. **健康探针拆分**：在 [`app/main.py`](../app/main.py) 保留 `/livez`（进程存活）并新增 `/readyz`（实际探活 Qdrant、Redis、业务只读 MySQL 与平台 MySQL 连通性）。

### 4.4 前端 / 企业 IM 接入清单
- 消费 `POST /api/v1/chat/stream` 的 7 类 SSE 事件（`status` / `citations` / `sql` / `chart` / `answer` / `done` / `error`）：
  - 展示节点进度条（“正在检索知识库…” → “正在执行只读 SQL…”）；
  - 渲染原文出处折叠卡片（`doc_name` + `section` + `source_url`）；
  - 渲染可折叠 SQL 核验框与 `echarts_option` 动态图表。

---

## 5. P2 — 规模化与持续运营

### 5.1 跨进程分布式限流与 Nginx 反向代理
- [`app/infra/redis_client.py`](../app/infra/redis_client.py) 当前使用单进程 `asyncio.Semaphore` 控制 GPU 并发。当 FastAPI 启动多个 Worker（`--workers N`）或多容器副本时，需替换为基于 Redis 的分布式令牌桶 / 信号量，防止总并发打爆内网 vLLM 显存。
- 前置 Nginx 反向代理配置需显式关闭缓冲以保证 SSE 实时到达前端：

```nginx
location /api/v1/chat/stream {
    proxy_pass http://127.0.0.1:8000;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_buffering off;
    proxy_cache off;
    chunked_transfer_encoding on;
    proxy_read_timeout 300s;
}
```

### 5.2 离线评测集（Eval）与 CI 门禁
- 从上线初期 `agent_audit_logs` 捞取真实 Badcase，沉淀 50~100 条黄金测试集（`evals/golden_dataset.jsonl`）：
  - **SQL 维度**：AST 合法率 100%、业务口径过滤条件命中率、查询结果与人工基准 SQL 一致率；
  - **RAG 维度**：Top-5 Recall、引用准确率、**越权防穿透用例 100% 拦截**（低权限账号绝对无法召回受限文档）。
- 每次调整 Prompt、切换模型量化版本或修改切分参数前，自动跑一遍离线 Eval 回归。

---

## 6. 分阶段上线排期与验收 Checklist

### 建议推进节奏
1. **Week 1（P0 打通内网链路）**：部署 DeepSeek V4.1 Flash + BGE 服务并对齐接口 → 接入 MySQL Checkpointer → 完成业务库只读授权与 Schema/Few-shot 灌库 → 补齐 PDF/Word 解析与 `Dockerfile`。
2. **Week 2（P1 安全加固与试点）**：接入 JWT/SSO 鉴权 → 改造 Token 级 SSE 与多轮缓存隔离 → 上线审计表与 `/readyz` → 联动前端/IM 开放 10~20 人种子用户灰度试跑。
3. **Week 3（P2 压测与全员推广）**：根据种子期日志修正口径字典与 Few-shot → 落地 Redis 跨进程限流与 Nginx 配置 → 跑通 50+ 题离线 Eval 回归 → 正式向部门 100 人全员开放。

### 上线前必查 Checklist
- [ ] `APP_MODE=prod` 下 `/readyz` 全部组件探活通过（Qdrant / Redis / 业务 MySQL / 平台 MySQL / DeepSeek / BGE）。
- [ ] 业务 MySQL 账号已实测验证执行 `INSERT`/`UPDATE`/`DELETE`/`DROP` 均被数据库层拒绝（不仅仅依赖 `sqlglot`）。
- [ ] 实测低权限测试账号无法通过直接问答、改写追问或缓存命中获取高权限部门文档片段。
- [ ] 多 Worker 模式下重启服务后，已有 `thread_id` 多轮对话可正常读取历史摘要与状态。
- [ ] 模拟 MySQL 慢查询与字段报错，验证超时熔断与有界自愈降级均能返回友好提示而非 500。
- [ ] Nginx 代理下 `curl -N` 实测 SSE 事件逐条即时到达，无整段缓冲延迟。
