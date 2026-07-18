# coze-studio Worker Layer Research

**Date:** 2026-07-18 (started 2026-07-19)
**Source repo:** https://github.com/coze-dev/coze-studio
**Local path:** `coze-studio-fork/`
**Commit cloned:** `22275b1c fix(plugin): oauth phishing (#2668)`

---

## TL;DR — Headline Finding

**coze-studio has NO `Worker` type in its Go backend.** The project uses the term "plugin" (and "tool" / "agent") instead. Our project's Worker abstraction maps to coze-studio's **Plugin** abstraction, but the wiring is fundamentally different:

- coze-studio plugins are **persistent entities in MySQL** registered via HTTP API and YAML config (not Go in-process singletons)
- The Go-side extension seam is `tool.Invocation` interface + `RegisterCustomTool()` — a **currently UNUSED** registry designed for in-process Go workers (this is our hook)
- There is no in-process "Worker pool" or "Capability → Worker" router anywhere in the codebase

Our `LocalWorkerRegistry` therefore needs to do two things:
1. **Bootstrap**: a Go shim inside coze-studio that registers our Python workers via the Custom-Tool path
2. **Bridge**: a Python-side mechanism that lets coze-studio dispatch Plugin/Tool invocations out-of-process to our orchestrator (which then routes to ClaudeCodeWorker / LocalVllmQwenWorker)

---

## 1. Worker Type Definition

**There is no `Worker` type in coze-studio.** The closest abstractions are:

### 1a. `tool.Invocation` — the actual worker interface (in-process Go)

`backend/domain/plugin/service/tool/invocation.go:23-25`

```go
type Invocation interface {
    Do(ctx context.Context, args *InvocationArgs) (request string, resp string, err error)
}
```

Single-method interface. Returns `(request, response, error)` — the request is captured for debugging, the response is what the agent sees.

### 1b. `crossplugin.InvokableTool` — eino/Tool interface

`backend/crossdomain/plugin/contract.go:46-49`

```go
type InvokableTool interface {
    Info(ctx context.Context) (*schema.ToolInfo, error)
    PluginInvoke(ctx context.Context, argumentsInJSON string, cfg workflow.ExecuteConfig) (string, error)
}
```

Wraps `Invocation` for the eino LLM framework (used by agents in `domain/agent/singleagent/internal/agentflow/`).

### 1c. The `pluginInvokableTool` runtime wrapper

`backend/domain/agent/singleagent/internal/agentflow/node_tool_plugin.go:87-148`

This is the actual struct an agent tool node holds. Fields:
- `userID` (string)
- `isDraft` (bool — online vs draft agent)
- `toolInfo` (`*pluginEntity.ToolInfo` — loaded from DB)
- `projectInfo` (`*model.ProjectInfo` — agent context)
- `pluginFrom` (`*bot_common.PluginFrom` — local vs SaaS)
- `conversationID` (int64)

Methods: `Info(ctx) (*schema.ToolInfo, error)` and `InvokableRun(ctx, argsJSON, opts...) (string, error)` — the latter is what eino calls.

### Mapping to our Worker protocol

| Our Python `Worker` | coze-studio Go analog |
|---|---|
| `name: str` | `ToolInfo.Name` (string field on `entity.ToolInfo`) |
| `capabilities: set[str]` | implicit in `ToolInfo.Operation` (OpenAPI3 paths/methods) |
| `async execute(task)` | `Invocation.Do(ctx, args)` or `InvokableTool.PluginInvoke(ctx, argsJSON)` |
| `async health_check()` | **no analog** — plugins don't have health checks; if they fail at runtime, `ExecuteTool` returns error |
| `SubTask.prompt` | `argumentsInJSON` (the LLM-generated args, not a free-form prompt) |
| `SubTask.context` | `InvocationArgs` struct (userID, plugin, tool, auth, project info) |

**Critical mismatch:** coze-studio tools receive **structured arguments** (parsed from OpenAPI schema), not free-form prompts. Our Python workers that take a `prompt` field will need an adapter.

---

## 2. Registration Mechanism

Coze-studio has **three** registration paths:

### 2a. **Built-in plugins** (loaded from YAML at startup)

`backend/domain/plugin/conf/load_plugin.go:133-257`

- Reads `backend/conf/plugin/pluginproduct/plugin_meta.yaml` (index of all built-in plugins)
- For each entry: reads the referenced OpenAPI3 YAML file
- Populates two in-memory maps: `pluginProducts map[int64]*PluginInfo` and `toolProducts map[int64]*ToolInfo`
- ~17 built-in plugins ship (bocha_search, lark_*, gaode_map, wolfram_alpha, etc.)

This is **read-only** at runtime — no Go code can register a new built-in plugin without rebuilding.

### 2b. **User plugins** (DB-persisted, registered via HTTP API)

`backend/application/plugin/registration.go:44-124` — `RegisterPluginMeta` handler

- POST to plugin registration endpoint → creates DB row → publishes resource event → searchable
- Plugin lives in MySQL, looked up by `PluginID` int64

This is **the production extension path** but requires:
- A running MySQL instance
- A valid OpenAPI3 YAML document
- The full coze-studio stack (ES, Redis, etc.)

### 2c. **Custom in-process tools** (Go-side registry) — **OUR HOOK**

`backend/domain/plugin/service/tool/invocation_custom_call.go:24-49`

```go
var customToolMap = make(map[string]Invocation)

func RegisterCustomTool(toolID string, t Invocation) error {
    if _, ok := customToolMap[toolID]; ok {
        return fmt.Errorf("custom tool path %s already registered", toolID)
    }
    customToolMap[toolID] = t
    return nil
}

func (c *customCallImpl) Do(ctx context.Context, args *InvocationArgs) (request string, resp string, err error) {
    if t, ok := customToolMap[fmt.Sprintf("%d", args.Tool.ID)]; ok {
        return t.Do(ctx, args)
    }
    return "", "", fmt.Errorf("custom tool not found")
}
```

**Key facts:**
- `customToolMap` is a process-local `map[string]Invocation`
- Key is the **tool ID as a string** (parsed from int64)
- Zero callers in the entire repo (`grep` confirms: only the definition itself)
- Dispatched from `backend/domain/plugin/service/exec_tool.go:602-613` when plugin manifest `API.Type == "coze-studio-custom"` (`crossdomain/plugin/consts/consts.go:26`)
- This is **the extension point we will use**

---

## 3. Scheduler Integration

The "scheduler" in coze-studio is **not a task scheduler in our sense** — it's the agent / workflow runtime. The relevant dispatch chain:

### 3a. Path A: Inside an Agent (most common for tool calls)

```
Agent (LLM decides to call tool)
  → agentflow.node_tool_plugin.newPluginTools()
    → wraps each tool as pluginInvokableTool (eino InvokableTool)
  → eino Tool.InvokableRun(ctx, argsJSON, ...)
    → crossplugin.DefaultSVC().ExecuteTool(ctx, req, opts)
      → PluginService impl (impl/plugin.go:54)
        → DomainSVC.ExecuteTool (exec_tool.go:45)
          → buildToolExecutor → getDraftAgentPluginInfo / getOnlineAgentPluginInfo / etc.
          → newToolInvocation(t) → switches on plugin.Manifest.API.Type:
              "cloud"  → tool.NewHttpCallImpl   (HTTP out)
              "mcp"    → tool.NewMcpCallImpl    (MCP protocol)
              "custom" → tool.NewCustomCallImpl (OUR HOOK)
          → invocation.Do(ctx, args)
```

### 3b. Path B: Inside a Workflow

```
Workflow Engine
  → node_llm or plugin node
    → same ExecuteTool dispatch
```

### 3c. Path C: Tool Debug

```
POST /api/plugin/debug
  → PluginApplicationService.DebugTool
    → ExecuteTool with ExecSceneOfToolDebug
```

**In all three paths, the dispatch lands in `exec_tool.go:653` and goes through `newToolInvocation(t).Do(ctx, invocation)`.** For a plugin whose manifest declares `api.type: "coze-studio-custom"`, the dispatch enters `customCallImpl.Do` and looks up `customToolMap` by tool ID.

### Capabilities-as-discovery

Coze-studio does **not** have a "capability → worker" router. The LLM itself decides which tool to call (based on each tool's `Info()` description). Our `CapabilityRouter` is a different design — coze-studio's equivalent is "the model reads tool descriptions and picks."

---

## 4. Routing Logic

**There is no explicit routing layer.** Routing happens in two places:

### 4a. Plugin-type routing (`exec_tool.go:602-613`)

```go
func newToolInvocation(t *toolExecutor) tool.Invocation {
    switch t.plugin.Manifest.API.Type {
    case consts.PluginTypeOfCloud:    return tool.NewHttpCallImpl(t.conversationID)
    case consts.PluginTypeOfMCP:      return tool.NewMcpCallImpl()
    case consts.PluginTypeOfCustom:   return tool.NewCustomCallImpl()
    default:                           return tool.NewHttpCallImpl(t.conversationID)
    }
}
```

This is a **type-based** switch, not a capability-based router.

### 4b. LLM-based tool selection

The eino LLM framework reads each tool's `Info().Name` and `Info().Desc`, presents them to the model, and lets the model emit a function call. This is coze-studio's effective "router."

### Implications for our `CapabilityRouter`

Our router (in `routing/capability_router.py`) is a different concept — it routes our own **SubTasks** to our own **Workers**. In the coze-studio integration, the question is: **how does a coze-studio Tool invocation reach our orchestrator?**

Answer: the Custom-Tool invocation pattern. We register a Go `Invocation` whose `Do` method:
1. Receives `*InvocationArgs` (which contains the LLM-generated JSON args)
2. Serializes to our `SubTask` format
3. Calls out to our orchestrator (via HTTP, gRPC, or stdio pipe)
4. Gets back a `WorkerResult`
5. Returns the result string

The Python side of the bridge (in our orchestrator) then uses our existing `CapabilityRouter` to pick which Worker (`ClaudeCodeWorker`, `LocalVllmQwenWorker`, etc.) actually executes.

---

## 5. Default Workers

### 5a. Built-in invocation implementations (Go)

| File | Invocation type | Purpose |
|------|-----------------|---------|
| `backend/domain/plugin/service/tool/invocation_http.go` | `HttpCallImpl` | Outbound HTTP plugin calls (the default) |
| `backend/domain/plugin/service/tool/invocation_mcp.go` | `McpCallImpl` | MCP-protocol plugins |
| `backend/domain/plugin/service/tool/invocation_custom_call.go` | `CustomCallImpl` | In-process Go-side custom tools — empty registry, our hook |
| `backend/domain/plugin/service/tool/invocation_saas.go` | (called separately) | SaaS-plugin routing |

### 5b. Built-in plugin products (config-driven)

`backend/conf/plugin/pluginproduct/` — 17 YAML files:
- `bocha_search.yaml` (web search)
- `gaode_map.yaml` (maps)
- `lark_*.yaml` (8 Lark/飞书 tools: auth, base, calendar, docx, message, sheet, task, wiki)
- `wolfram_alpha.yaml`, `image_compression.yaml`, `library_search.yaml`, `maker_smart_design.yaml`, `sohu_hot_news.yaml`, `sky_eye_check.yaml`, `worth_buying.yaml`, `chestnut_sign.yaml`

### 5c. Simplest plugin lifecycle trace: `HttpCallImpl`

This is the "hello world" of coze-studio plugin execution.

1. **YAML declaration**: `backend/conf/plugin/pluginproduct/bocha_search.yaml` declares the OpenAPI3 doc with one operation `/v1/web-search` POST.
2. **Index entry**: `backend/conf/plugin/pluginproduct/plugin_meta.yaml` lists `plugin_id: <int>`, `openapi_doc_file: bocha_search.yaml`, `tools: [{tool_id, method, sub_url}]`.
3. **Startup load**: `loadPlugin.go:133` reads meta.yaml → parses each OpenAPI3 doc → populates `pluginProducts` and `toolProducts` maps.
4. **ID check**: `init.go:79` (`checkIDExist`) ensures no DB collision with these IDs.
5. **Agent discovery**: when an agent is built, `node_tool_plugin.go:45-85` (`newPluginTools`) queries `MGetAgentTools` → wraps each in `pluginInvokableTool`.
6. **Execution** (the full path):
   ```
   eino InvokableRun
     → crossplugin.DefaultSVC().ExecuteTool (impl/plugin.go:54)
       → DomainSVC.ExecuteTool (exec_tool.go:45)
         → buildToolExecutor (line 143) → fetches entity from DB
         → acquireAccessTokenIfNeed (line 96) → OAuth if needed
         → toolExecutor.execute (line 615)
           → newToolInvocation(t) → HttpCallImpl (cloud type)
           → invocation.Do(ctx, args) (invocation_http.go)
             → assemble HTTP request from OpenAPI schema
             → make HTTP call to plugin's ServerURL
             → parse response per schema
   ```

**File paths for the simplest trace:** start at `exec_tool.go:45` → `buildToolExecutor` (line 143) → `toolExecutor.execute` (line 615) → `newToolInvocation` (line 602) → `invocation_http.go`.

---

## 6. Extension Points (for our LocalWorkerRegistry)

### 6a. Primary hook: `RegisterCustomTool` (in-process Go)

**File:** `backend/domain/plugin/service/tool/invocation_custom_call.go:26-34`

```go
func RegisterCustomTool(toolID string, t Invocation) error {
    if _, ok := customToolMap[toolID]; ok {
        return fmt.Errorf("custom tool path %s already registered", toolID)
    }
    customToolMap[toolID] = t
    return nil
}
```

**Analysis:**
- Pure Go, no DB, no MySQL, no plugin YAML needed at runtime
- Process-local (lost on restart, must re-register on boot)
- Returns error on duplicate → safe to call multiple times
- Tool ID is `string` (we'll convert our int64 tool IDs)
- `Invocation` is the existing 1-method interface — minimal adapter surface

**Where to call it:** from a new `init()` block or from a CLI entrypoint. Since our orchestrator is Python and coze-studio is Go, we need a thin Go binary that:
1. Imports coze-studio's `tool` package
2. Wires our Python orchestrator (via HTTP or stdin/stdout pipe)
3. Calls `RegisterCustomTool` once per tool we expose

### 6b. Where to inject the call

**Two viable spots:**

| Option | File:line | Pros | Cons |
|--------|-----------|------|------|
| **A. New `init.go` in our LocalWorkerRegistry package** | new file: `backend/localworkerregistry/init.go` | Self-contained, doesn't touch existing code | Requires the package to be imported somewhere (e.g., via blank import in `application.Init`) |
| **B. Modify `application.Init`** | `backend/application/application.go` (need to read) | Explicit, follows existing pattern | Touches shared code, merge conflicts on upstream sync |

**Recommendation:** Option A (new package + blank import) — same pattern coze-studio itself uses for internal registrations.

### 6c. How `customToolMap` is consumed

`invocation_custom_call.go:43-49` — `customCallImpl.Do` looks up by `args.Tool.ID` (the int64 tool ID from the DB or product config). **Implication:** even for Custom-typed plugins, the plugin/tool still needs to exist somewhere the executor can find it. For our bridge:

- **Path 1 (lightweight):** ship a minimal `plugin_meta.yaml` entry + OpenAPI3 doc for each Python worker, with `api.type: "coze-studio-custom"`, then wire them at startup via `RegisterCustomTool`. This requires the DB check in `init.go:79` to pass — i.e., the IDs must not collide.
- **Path 2 (heavier):** insert via the HTTP `RegisterPlugin` API at startup (requires DB & middleware running). Probably overkill.

**Recommended:** Path 1, using tool IDs we control (e.g., allocate a private ID range).

---

## 7. Implementation Plan for LocalWorkerRegistry

### 7a. Concrete files to create

All paths relative to `coze-studio-fork/backend/`:

1. **`localworkerregistry/localworkerregistry.go`** — the Go-side adapter package
2. **`localworkerregistry/python_bridge.go`** — HTTP client that calls our Python orchestrator
3. **`localworkerregistry/invocation_impl.go`** — implements `tool.Invocation` interface
4. **`localworkerregistry/init.go`** — registers all workers on startup via `RegisterCustomTool`
5. **`conf/plugin/pluginproduct/localworkerregistry.yaml`** — minimal OpenAPI3 doc per worker
6. **`conf/plugin/pluginproduct/localworkerregistry_meta_entry.yaml`** — or inline in `plugin_meta.yaml`

Plus, in our orchestrator repo:
- **`/home/morgan/projects/orchestrator/localworkerregistry/server.py`** — Python HTTP server that receives invocations from Go and dispatches via our `CapabilityRouter`

### 7b. Sketch: Go-side adapter

```go
// backend/localworkerregistry/invocation_impl.go
package localworkerregistry

import (
    "context"
    "fmt"

    "github.com/coze-dev/coze-studio/backend/domain/plugin/service/tool"
)

type localInvocation struct {
    toolID     string
    bridge     *PythonBridge
    capability string // e.g., "code_generation"
}

func (l *localInvocation) Do(ctx context.Context, args *tool.InvocationArgs) (request string, resp string, err error) {
    // 1. Serialize to our SubTask format
    req := SubTaskRequest{
        ID:                 fmt.Sprintf("coze-%d-%d", args.Tool.ID, args.ConversationID),
        CapabilityRequired: l.capability,
        Prompt:             args.ArgsInJson, // JSON string from LLM
        Context: map[string]any{
            "user_id":      args.UserID,
            "plugin_id":    args.Plugin.ID,
            "tool_id":      args.Tool.ID,
            "conversation": args.ConversationID,
        },
        TimeoutSec: 60,
    }

    // 2. Call Python orchestrator over HTTP
    result, err := l.bridge.Execute(ctx, req)
    if err != nil {
        return args.ArgsInJson, "", fmt.Errorf("local worker failed: %w", err)
    }

    // 3. Return — response string goes back to the LLM as the tool result
    return args.ArgsInJson, result.Output, nil
}
```

### 7c. Sketch: registration

```go
// backend/localworkerregistry/init.go
package localworkerregistry

import (
    "github.com/coze-dev/coze-studio/backend/domain/plugin/service/tool"
)

func Init(orchestratorURL string) error {
    bridge := NewPythonBridge(orchestratorURL)

    // Each entry mirrors a Python Worker in our orchestrator
    registrations := []struct {
        toolID     string
        capability string
    }{
        {"100001", "code_generation"}, // → ClaudeCodeWorker
        {"100002", "code_review"},     // → ClaudeCodeWorker
        {"100003", "text_generation"}, // → LocalVllmQwenWorker
    }

    for _, r := range registrations {
        inv := &localInvocation{
            toolID:     r.toolID,
            capability: r.capability,
            bridge:     bridge,
        }
        if err := tool.RegisterCustomTool(r.toolID, inv); err != nil {
            return fmt.Errorf("register %s: %w", r.toolID, err)
        }
    }
    return nil
}
```

### 7d. Sketch: Python-side bridge

```python
# /home/morgan/projects/orchestrator/localworkerregistry/server.py
from fastapi import FastAPI
from workers import ClaudeCodeWorker, LocalVllmQwenWorker
from routing.capability_router import CapabilityRouter
from workers.base import SubTask

app = FastAPI()

# Reuse our existing workers + router
workers = [ClaudeCodeWorker(), LocalVllmQwenWorker()]
router = CapabilityRouter(workers)

@app.post("/execute")
async def execute(req: dict) -> dict:
    task = SubTask(
        id=req["id"],
        capability_required=req["capability_required"],
        prompt=req["prompt"],
        context=req.get("context", {}),
        timeout_sec=req.get("timeout_sec", 60),
    )
    worker = router.route(task)
    result = await worker.execute(task)
    return {"output": result.output, "success": result.success, "error": result.error}
```

### 7e. Wire-up via blank import

In `backend/main.go` (or a new bootstrap call site):

```go
import (
    _ "github.com/coze-dev/coze-studio/backend/localworkerregistry"
    // ...
)
```

If the blank import runs `init()` automatically, no other code changes needed. Otherwise add an explicit `localworkerregistry.Init(os.Getenv("ORCHESTRATOR_URL"))` call in `application.Init`.

### 7f. Tool ID allocation

The built-in plugins use small int64s (visible in `plugin_meta.yaml`). To avoid collision:
- Allocate IDs starting from `100000` for our local workers
- Each must have a corresponding entry in `plugin_meta.yaml` referencing a minimal OpenAPI3 doc

---

## 8. Open Questions / Risks

### 8a. Structured args vs free-form prompts

**Risk: HIGH.** Coze-studio's `Invocation.ArgsInJson` is **JSON validated against an OpenAPI3 schema** — not a free-form prompt. Our `ClaudeCodeWorker` and `LocalVllmQwenWorker` both take a `prompt` field.

**Possible mitigations:**
1. Author OpenAPI3 schemas whose `args.query` (single required string param) is what becomes the worker's prompt
2. The LLM in coze-studio will see `query: string` as the only meaningful arg and fill it with the user's intent
3. If we need richer context, we can pack it into the JSON and parse on Python side

**Decision needed before Task 7:** confirm OpenAPI3 schema shape for each worker.

### 8b. Custom-call path is wired but unproven

`RegisterCustomTool` has **zero callers** in the entire repo. It's designed-but-untested. Risk:
- The `customCallImpl.Do` lookup may have edge cases not yet hit
- The plugin manifest's `api.type: "coze-studio-custom"` may need other fields set (we'd discover via runtime errors)

**Mitigation:** first PR should register one trivial worker (e.g., an "echo" tool) and verify end-to-end before wiring real workers.

### 8c. `Invocation` returns a `request` string

`Do(ctx, args) (request, resp, err)` — the `request` is the outbound HTTP request for debugging. For our case it's just the input JSON. Probably fine but worth confirming the calling code doesn't depend on it being a specific format.

### 8d. Single-process assumption

`customToolMap` is in-memory per process. If coze-studio runs multi-instance (Hertz allows it), each instance must register independently. Our Python orchestrator is currently single-instance too, so this is fine for Phase 1.

### 8e. DB startup check may reject custom tools

`backend/application/plugin/init.go:79` (`checkIDExist`) iterates `pluginProducts` and verifies none exist as draft plugins in DB. Our local-worker tool IDs (100001+) must not have been registered in MySQL or this check fails at startup. If our tools conflict with a fresh DB, the issue manifests as `ErrPluginIDExist`.

**Mitigation:** document that our tool-ID range (100000+) must be reserved in any coze-studio DB.

### 8f. Plugin manifest vs runtime registration

Even though we register the `Invocation` in-process via `RegisterCustomTool`, the plugin manifest must still exist somewhere (either `plugin_meta.yaml` for built-ins or DB for user plugins) so that `MGetAgentTools` can return it when an agent is configured. This means we need to add YAML entries even for our Python-backed tools.

**Alternative:** skip the agent-binding layer entirely and trigger tool invocations directly from workflows (where the tool ID can be hard-coded).

### 8g. Context propagation

`InvocationArgs` carries `userID`, `conversationID`, `projectInfo` (agent version). We need to decide what context our Python workers receive. The sketch above passes user_id, plugin_id, tool_id, conversation — should be enough for Phase 1.

### 8h. Error semantics

`Invocation.Do` returns `(request, resp, err)`. If our worker returns `success=False`, we need to decide:
- Return the error string as `resp` (LLM sees the error message as tool output) — recommended
- Return empty `resp` + non-nil `err` (coze-studio may treat as a hard tool failure)

**Decision:** start with option 1 (return error as response string), refine if needed.

---

## Appendix: Verified File Paths

All paths under `/home/morgan/projects/orchestrator/coze-studio-fork/backend/`:

- `domain/plugin/service/tool/invocation.go` — `Invocation` interface
- `domain/plugin/service/tool/invocation_custom_call.go` — `RegisterCustomTool` + `customToolMap`
- `domain/plugin/service/tool/invocation_http.go` — `HttpCallImpl`
- `domain/plugin/service/tool/invocation_mcp.go` — `McpCallImpl`
- `domain/plugin/service/exec_tool.go` — `ExecuteTool` (line 45) + `newToolInvocation` (line 602)
- `domain/plugin/conf/load_plugin.go` — YAML-driven built-in plugin loading (line 133)
- `domain/plugin/conf/config.go` — plugin config init
- `application/plugin/init.go` — `PluginApplicationSVC` wiring (line 84), `checkIDExist` (line 79)
- `application/plugin/registration.go` — `RegisterPluginMeta` (line 44), `RegisterPlugin` (line 126)
- `crossdomain/plugin/contract.go` — `PluginService` interface + `InvokableTool` interface
- `crossdomain/plugin/impl/plugin.go` — `impl` struct, `InitDomainService` (line 37)
- `crossdomain/plugin/model/plugin.go` — `PluginInfo`, `BindToolInfo`
- `crossdomain/plugin/consts/consts.go` — `PluginTypeOfCustom = "coze-studio-custom"` (line 26)
- `domain/agent/singleagent/internal/agentflow/node_tool_plugin.go` — `newPluginTools` (line 45), `pluginInvokableTool` (line 87)
- `conf/plugin/pluginproduct/` — 17 built-in plugin YAMLs
- `main.go` — entry point, Hertz server

---

## Status

All 8 sections complete. Ready for Task 7.
