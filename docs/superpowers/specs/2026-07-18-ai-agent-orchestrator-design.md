# AI Agent Orchestrator — Design Spec

**Date**: 2026-07-18
**Author**: Morgan (via brainstorming with Claude)
**Status**: Draft (awaiting user review)
**Project location**: `/home/morgan/projects/orchestrator/`

---

## 1. Motivation

Morgan 已经本地运行 5 个独立 AI Agent 程序（Claude Code / Mimo Code / Hermes / OpenClaw / OpenCode），每个直连不同 LLM API，能力各异。希望构建一个**统一编排器（Orchestrator）**：

- 接收总任务 → 拆分为子任务 → 路由到合适的 Worker Agent
- 控制执行顺序（串行/并行/依赖）
- 收集 + 合并 + 校验结果
- 容错（卡死 → 重试/换 Worker/终止）
- 资源分配（哪个 Worker 空闲派哪个）

参考来源：
- **Coze 网络版**（最接近的产品形态，云付费版）
- **coze-studio 开源版**（已在本地部署，作为 Orchestrator 的后端调度器）
- **Paseo / Herdr**（已部署，作为 provider 抽象层参考）
- **SakanaAI Conductor / TRINITY / Fugu**（未开源，仅作理念参考）

核心目标：**本地部署、免费、可扩展到联邦协同**（让外部 Agent 也能加入调度）。

---

## 2. Goals & Non-Goals

### Phase 1 (本次 MVP) Goals
- Fork `coze-studio` 到新目录，**不动现有部署**
- 改造其 Worker 注册层，让它能接受**本地 CLI 子进程**作为 Worker
- 接通 2 个 Local Worker Adapter：`claude_code`、`local_vllm_qwen`
- 跑通 **1 个端到端示例任务**（3-5 步），证明调度/路由/合并可行
- Worker 接口设计成 **local/remote 无关**，Phase 6 扩展无需改核心

### Non-Goals（Phase 1 不做）
- UI Dashboard（Phase 4）
- 5 个 Worker 全接入（Phase 2）
- 容错策略（Phase 3）
- 本地指挥脑 LLM（Phase 5，可选）
- 联邦/网络 Agent 接入（Phase 6）
- 鉴权 / 多用户 / 持久化历史（Phase 6+）

---

## 3. Architecture

**Phase 1 (revised 2026-07-19):** Python standalone orchestrator. Workers + Router + CLI; coze-studio integration deferred to Phase 2.

```
┌────────────────────────────────────────────────────────┐
│  CLI / 用户（Morgan）                                  │
└──────────────┬─────────────────────────────────────────┘
               │ 自然语言任务
               ▼
┌────────────────────────────────────────────────────────┐
│  Python Orchestrator（entrypoints/cli.py）              │
│  ┌──────────────────────────────────────────────────┐  │
│  │  Task Parser（Phase 1：hardcoded DAG 模板）        │  │
│  │  CapabilityRouter（first-match 规则）              │  │
│  │  Executor（顺序执行 DAG）                          │  │
│  │  Result Merger（合并 + 写 outputs/）               │  │
│  └──────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────┘
                        │
        ┌───────────────┼───────────────┐
        ▼               ▼               ▼
┌──────────────┐ ┌──────────────┐ ┌────────────────────┐
│ ClaudeCode   │ │ LocalVllm    │ │ Future: more       │
│ Worker       │ │ QwenWorker   │ │ Workers / Remote   │
│ (subprocess) │ │ (HTTP)       │ │ (Phase 2+)         │
└──────────────┘ └──────────────┘ └────────────────────┘
```

**Phase 2+:** Add coze-studio integration as an alternative orchestrator backend. Workers remain unchanged; Python orchestrator becomes one of several possible front-ends. See `docs/superpowers/research/2026-07-18-coze-studio-worker-layer.md` for Phase 2 design.

**关键边界**：
- **Worker Adapter 是契约**：所有 Worker 实现同一 `Worker` 接口（`name`、`capabilities`、`execute()`、`health_check()`）
- **Capability 路由**：基于规则的能力匹配（Phase 1 写死；Phase 5 升级为 LLM 路由）
- **Task Parser**：Phase 1 写死 DAG 模板，Phase 2+ 用 LLM 拆解自然语言任务

---

## 4. Components

### 4.1 Worker 接口（`workers/base.py`）

```python
class Worker(Protocol):
    name: str
    capabilities: set[str]  # {"code", "vision", "long_context", "reasoning", ...}

    async def execute(self, task: SubTask) -> WorkerResult:
        """执行子任务，返回结果或抛出异常"""

    async def health_check(self) -> HealthStatus:
        """心跳检查（Phase 1 可简化/跳过）"""
```

**`WorkerResult`**：
```python
class WorkerResult:
    success: bool
    output: str           # 子任务输出（文本/Markdown/代码块）
    artifacts: dict       # 附件（如生成的文件路径、图片 base64）
    metadata: dict        # 执行时间、token 消耗等
    error: str | None
```

**`SubTask`**（Orchestrator → Worker 的最小单元）：
```python
class SubTask:
    id: str
    capability_required: str   # 路由键，如 "code"
    prompt: str
    context: dict             # 上游结果（依赖注入）
    timeout_sec: int
```

### 4.2 Phase 1 的 2 个 Worker Adapter

| Worker | 通信方式 | 能力标签 | 实现 |
|---|---|---|---|
| `claude_code` | 子进程（`claude` CLI，stdin/stdout JSON） | `code`, `reasoning`, `long_context` | 调用 Claude Code CLI，传 prompt，解析 JSON 输出 |
| `local_vllm_qwen` | HTTP（`http://localhost:8000/v1/chat/completions`） | `reasoning`, `code`, `general` | OpenAI-compatible 协议，Qwen3.6-35B-A3B NVFP4 |

### 4.3 Orchestrator 改动点（fork coze-studio 后）

需要修改的文件（**预计 < 500 行 diff**）：
1. `backend/infra/worker/registry/` — 新增 `LocalWorkerRegistry`，注入到调度器
2. `backend/infra/router/` — 覆盖默认路由，加入 `CapabilityRouter`
3. 新增 `workers/base.py`、`workers/claude_code.py`、`workers/local_vllm_qwen.py`（独立目录，不污染 coze-studio）
4. 新增 `entrypoints/cli.py` — CLI 入口（绕过 coze-studio 默认 web UI）

**不改**：调度器核心、DAG、Web UI、Plugin 系统。

### 4.4 CLI 入口（`entrypoints/cli.py`）

```
$ orchestrator run "帮我写一个 Python 脚本读 /tmp/data.csv 出报告"

[Task Parser] Phase 1 走 hardcoded 模板：CSV→报告任务 = 4 步 DAG（见 §5）
[Router] capability=code, primary=claude_code
[Executor] DAG 节点 1/3: claude_code → 写出 CSV 解析脚本
[Executor] DAG 节点 2/3: local_vllm_qwen → 生成报告模板
[Executor] DAG 节点 3/3: claude_code → 执行脚本，输出报告
[Result Merger] 合并结果 → /home/morgan/orchestrator_outputs/2026-07-18-task-001/
```

---

## 5. Data Flow（Phase 1 端到端示例）

```
用户输入自然语言任务
  ↓
[Task Parser] LLM 拆分为 N 个子任务（Phase 1 简化：写死 3-5 步模板）
  ↓
[Capability Router] 为每个子任务选 Worker
  ↓
[Executor] 按 DAG 执行（串行/并行）
  ↓
[Worker.execute(task)] → WorkerResult
  ↓
[Result Merger] 合并 → 最终输出
  ↓
CLI 打印 + 写到 outputs/<timestamp>/
```

**端到端示例任务**（Phase 1 验收）：
> 输入：「用 Python 写一个脚本，读 /tmp/sample.csv，统计每列均值，输出 Markdown 报告」
>
> DAG：
> - 节点 1（`code`）：`claude_code` 写脚本 → `/tmp/orch_test/report.py`
> - 节点 2（`general`）：`local_vllm_qwen` 写报告模板
> - 节点 3（`code`）：`claude_code` 执行脚本，捕获 stdout
> - 节点 4（`general`）：`local_vllm_qwen` 把数据填进模板，输出最终 Markdown
>
> **通过标准**：输出的 Markdown 文件内容正确、脚本可独立运行、整体耗时 < 2 分钟。

---

## 6. Error Handling（Phase 1 简化版）

- **Worker 异常**：捕获后打印错误 → 整个任务标记失败 → 退出（Phase 1 不重试）
- **CLI 子进程超时**：`timeout_sec` 强杀（Phase 1 默认 60s）
- **HTTP Worker 失败**：抛异常，不自动 fallback（Phase 3 加重试）
- **路由无匹配**：抛 `NoCapabilityError`，提示用户

---

## 7. Testing Strategy

| 类型 | Phase 1 范围 |
|---|---|
| 单元 | `Worker.execute()`（mock LLM/CLI）、`CapabilityRouter` 路由逻辑 |
| 集成 | `LocalWorkerRegistry` 注册/调用 `claude_code`、`local_vllm_qwen` |
| E2E | 1 个端到端示例任务（写 CSV → 出报告） |
| 手工 | Morgan 跑 3 个不同类型的任务验证 |

CI 不在 Phase 1 范围（本地单人项目）。

---

## 8. Phase Roadmap

| Phase | 内容 | 依赖 | 估时 |
|---|---|---|---|
| **0** | 调研 coze-studio 源码（DDD/调度器/Worker 注册层） | — | 1 周 |
| **1** ⭐ | MVP：fork coze-studio + 2 个 Local Worker Adapter + 1 个 e2e 任务 | Phase 0 | 1-2 周 |
| 2 | 5 个 Worker 全接入（Hermes / OpenClaw / OpenCode / Mimo Code） | Phase 1 | 1-2 周 |
| 3 | 容错（重试 / fallback / 超时）+ 资源监控 | Phase 2 | 1-2 周 |
| 4 | Web UI Dashboard（任务 DAG 可视化、Worker 状态） | Phase 3 | 2-3 周 |
| 5 | 本地指挥脑（用本地小模型做路由决策） | Phase 4 | 2-4 周（可选） |
| 6 | **Federated**：远程 Agent 注册 + 鉴权 + 心跳 | Phase 3 | 3-4 周 |

---

## 9. Phase 1 详细步骤

按顺序执行，每步可独立验证：

### Step 1 — 项目骨架
1. 在 `/home/morgan/projects/orchestrator/` 创建目录结构（已建）
2. 初始化 git 仓库（已完成）
3. 写 `README.md`（项目介绍、Phase 1 范围、快速开始）

### Step 2 — 读懂 coze-studio Worker 层
1. 从 GitHub clone 一份 coze-studio 到 `/home/morgan/projects/orchestrator/coze-studio-fork/`
2. 阅读 `backend/infra/worker/` 目录，搞清楚：Worker 怎么注册、调度器怎么找 Worker、默认路由逻辑
3. 在 `docs/superpowers/research/2026-07-18-coze-studio-worker-layer.md` 写调研笔记

### Step 3 — 写 Worker 接口
1. 创建 `workers/base.py`（定义 `Worker`、`SubTask`、`WorkerResult`、`HealthStatus` Protocol）
2. 创建 `workers/__init__.py`（导出）
3. 写 5 个单元测试覆盖接口契约

### Step 4 — 实现 2 个 Worker Adapter
1. `workers/claude_code.py` — 通过 subprocess 调 `claude` CLI，JSON 输出
2. `workers/local_vllm_qwen.py` — HTTP 调本地 vLLM OpenAI-compatible API
3. 各写 2 个测试：mock 模式 + 真实联通模式

### Step 5 — 改 coze-studio Worker 注册层
1. 在 `coze-studio-fork/backend/infra/worker/registry/` 新增 `LocalWorkerRegistry`
2. 让它能加载我们写的 `workers/` 下的 Adapter
3. 写一个集成测试：注册 2 个 Worker，调度器能找到它们

### Step 6 — 写 CapabilityRouter
1. 新增 `routing/capability_router.py`
2. 规则：`task.capability_required` 匹配 `worker.capabilities`，取第一个
3. 写测试覆盖：完全匹配、部分匹配、无匹配 3 种情况

### Step 7 — CLI 入口
1. 新增 `entrypoints/cli.py`：`orchestrator run "<prompt>"`
2. 接入 Task Parser（Phase 1 简化：写死 1 个模板）+ Executor + Result Merger
3. 输出到 `outputs/<timestamp>/`

### Step 8 — 端到端验证
1. 跑 Phase 1 验收任务（CSV → 报告）
2. 记录耗时、token 消耗、失败/重试次数
3. 写 Phase 1 总结到 `docs/superpowers/specs/2026-07-18-phase1-retro.md`

---

## 10. File Structure

```
/home/morgan/projects/orchestrator/
├── README.md
├── .gitignore
├── coze-studio-fork/              # ✅ 已 commit（保留我们改的 + 上游基线）
│                                  # 后台是 Go，前端是 TypeScript
├── workers/                       # Python（独立进程，通过 stdio/HTTP 与 Go 调度器通信）
│   ├── __init__.py
│   ├── base.py                    # Worker / SubTask / WorkerResult Protocol
│   ├── claude_code.py             # LocalWorker Adapter
│   └── local_vllm_qwen.py         # LocalWorker Adapter
├── routing/
│   ├── __init__.py
│   └── capability_router.py
├── entrypoints/
│   ├── __init__.py
│   └── cli.py                     # orchestrator run "<prompt>"
├── tests/
│   ├── test_workers_base.py
│   ├── test_workers_claude_code.py
│   ├── test_workers_local_vllm_qwen.py
│   ├── test_capability_router.py
│   └── e2e_csv_to_report.py
├── outputs/                       # ❌ .gitignore 排除（运行时生成）
└── docs/
    └── superpowers/
        ├── specs/
        │   └── 2026-07-18-ai-agent-orchestrator-design.md  ← 本文件
        └── research/
            └── 2026-07-18-coze-studio-worker-layer.md     ← Step 2 产物
```

**`.gitignore` 内容**（Phase 1 范围）：
```
outputs/
__pycache__/
*.pyc
.venv/
.env
*.log
```

**Polyglot 架构说明**：
- 调度器（coze-studio fork）= Go
- Worker Adapter（`workers/`）= Python
- 跨语言通信通过**进程边界 + stdio/HTTP**，Worker 接口即语言无关契约
- Go 端通过 `os/exec` 调 Python Worker；Python 端通过 subprocess/HTTP 与本地模型通信

**coze-studio-fork 处理策略**：直接 commit，不走 submodule
- 理由：submodule 增加心智负担；MVP 阶段不期望频繁 rebase 上游
- 代价：仓库体积大（coze-studio ~几百 MB），可接受

---

## 11. 风险与开放问题

| 风险 | 应对 |
|---|---|
| coze-studio Worker 注册层耦合紧，难以扩展 | Phase 0 调研后确认；不行则降级到「HTTP 包装 + 旁路调度」混合方案 |
| Claude Code CLI 输出格式不固定 | Phase 1 用 JSON 模式强制结构化输出；失败时降级到文本后正则提取 |
| 本地 vLLM 不可用 | 测试时先确认 vLLM 在跑（`curl http://localhost:8000/v1/models`） |
| Phase 1 完成后用户不满意整体方向 | 切换到做法 C（自写最小调度器），Worker Adapter 代码可复用 |

**开放问题（待 Phase 0 调研后回答）**：
- coze-studio 的 Task Parser 是 LLM 驱动还是规则驱动？是否需要替换？
- 默认 Web UI 是否会暴露我们注入的 Local Worker？需要权限隔离吗？

---

## 12. 引用

- Coze 网络版：https://www.coze.cn/
- coze-studio 开源：https://github.com/coze-dev/coze-studio
- Paseo：https://paseo.sh/
- Herdr：https://github.com/ogulcancelik/herdr
- SakanaAI Conductor / TRINITY 论文：https://sakana.ai
- OpenFugu 逆向：https://github.com/trotsky1997/OpenFugu
- Morgan 现有项目设想：`/home/morgan/文档/my/Agent Orchestrator/orchestrator.odt`