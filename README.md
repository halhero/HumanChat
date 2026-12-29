# HumanChat

HumanChat is a Web-oriented chat Agent built with FastAPI, LangGraph, LangChain,
long-term memory, managed checkpoints, local tools, and optional MCP servers.

The project uses a separated frontend/backend architecture. The Python process owns Agent
resources and speech provider clients; microphone capture and audio playback stay in the
browser where the user's devices actually live.

## Architecture

```text
React + TypeScript frontend
        |
        | JSON API / Server-Sent Events
        v
FastAPI adapter
        |
        v
ConversationService       HumanChatApplication
  - active turns            - session use cases
  - stream/cancel/review     - resource ownership
  - browser event protocol  - safe graph boundary
        |
        +--> LangGraph + Checkpointer
        +--> MemoryService
        +--> VoiceResource -> STT / GPT-SoVITS-compatible TTS
        +--> ToolRegistry
                 +--> local tools
                 +--> MCP tools
```

`HumanChatApplication` is the backend boundary. FastAPI does not access repositories,
checkpointers, memory stores, or tool providers directly.

## Project Structure

```text
HumanChat/
  characters/                 # Character prompts
  config/                     # MCP configuration example
  data/                       # Local runtime data
  human_chat/
    api/                      # FastAPI factory, dependencies, routes, schemas
    application.py            # Application use cases and resource composition
    conversation/             # Active turn state and browser event protocol
    checkpointing.py          # Managed LangGraph checkpointer
    character.py              # Character prompt model and loader
    config.py                 # Environment settings
    agent/                    # Turn graph, request understanding, ReAct and Plan-Execute
    execution.py              # Stable checkpoint types for plan steps and results
    context/                  # Model request assembly, history and input budget
    assistant/                # Persona instructions and spoken reply scripts
    memory/                   # Records, formation, retrieval, context, jobs and persistence
    messages.py               # Shared source identity and provenance
    voice/                    # STT, TTS, and optional local TTS process lifecycle
    mcp_*.py                  # MCP configuration and providers
    session_*.py              # Session model, repository contract and JSON persistence
    tool_registry.py          # Live, ordered registry of tool registrations
    local_tools/              # Restricted file worker
  web/                        # React, TypeScript, Vite frontend
  tests/                      # Current backend regression tests
  资料/                       # Design and change records
```

## Setup

Install dependencies:

```powershell
pip install -r requirements.txt
```

For development checks:

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

Create local settings:

```powershell
Copy-Item .env.example .env
```

Set at least the model API key:

```env
OPENAI_API_KEY="your_api_key_here"
```

The default model endpoint is OpenAI-compatible and can be changed with:

```env
HUMANCHAT_LLM_MODEL="qwen3.5-flash"
HUMANCHAT_LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
```

## Run Backend

```powershell
python -m human_chat.api
```

The default address is `http://127.0.0.1:8000`. Readiness endpoint:

```text
GET http://127.0.0.1:8000/api/v1/health
```

Backend bind and allowed frontend origins are configurable:

```env
HUMANCHAT_API_HOST="127.0.0.1"
HUMANCHAT_API_PORT="8000"
HUMANCHAT_API_CORS_ORIGINS="http://127.0.0.1:5173,http://localhost:5173"
```

Open the local Web UI and confirm the prefilled settings to start HumanChat. Until
confirmation only setup and provider probes are available. Confirmation opens the
checkpointer, memory, MCP bridge, tools, and graph once for this process. Refreshing
does not reopen them. Later settings changes take effect after restarting the service.

## Run Frontend

Use Node.js `20.19+` or `22.12+`, then install and start the Vite development server:

```powershell
Set-Location web
pnpm install
pnpm dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api` requests to the backend at
`http://127.0.0.1:8000`, so the backend should be running at the same time. A different
API prefix can be supplied with `VITE_API_BASE_URL`.

Build the production frontend, then start only FastAPI:

```powershell
pnpm build
Set-Location ..
python -m human_chat.api
```

The complete application is then available at `http://127.0.0.1:8000`. Hashed Vite
assets receive long-lived cache headers, while `index.html` is never cached. Override the
build directory only when deployment uses a different layout:

```env
HUMANCHAT_FRONTEND_DIST_PATH="web/dist"
```

### Conversation API

All browser endpoints are versioned under `/api/v1`:

```text
GET  /sessions                         list recent sessions
POST /sessions                         create a session
GET  /sessions/{session_id}            read metadata and message history
GET  /sessions/{session_id}/turn       recover active or checkpointed review state
POST /sessions/{session_id}/turns      start a turn as an SSE response
GET  /turns/{turn_id}                  read active or retained turn status
POST /turns/{turn_id}/reviews/{item_id}/decision  accept one live answer or approval
POST /turns/{turn_id}/decision         resume a graph interrupt as an SSE response
POST /turns/{turn_id}/cancel           request cooperative cancellation
GET  /voice/capabilities               discover optional speech features
POST /voice/transcriptions             upload audio and receive text
POST /voice/speech                     synthesize text as audio
```

Conversation streams send stable public events such as `turn.progress`,
`message.completed`, `review.updated`, `review.required`, `turn.completed`, `turn.cancelled`, and
`turn.failed`. Internal graph state and routine tool-call traces are not part of the
browser contract. The response header `X-Turn-ID` identifies the turn for status,
review, and cancellation requests.

Both views consume `review.updated` snapshots on the original stream. An item
decision acknowledges one item; it does not open a new stream or wait for the
other cards. Each expires five minutes after registration. Only explicit clicks
can approve an operation. An answer is not permission. Stopping cancels the turn,
not just a card. Disconnects and restarts do not replay pending tool calls.
Only a genuine LangGraph interrupt uses `review.required` and the turn-level
decision endpoint. Automatic memory maintenance has no review phase.

## Character

The character file keeps text behavior and an optional voice profile:

```yaml
id: nanami
name: 七海
reply_language: ja
system_prompt: |
  你是一个聊天助手，请你根据用户的问题以及提供的上下文给出适当的回复。
tts:
  ref_audio_path: D:/path/to/reference.wav
  prompt_text: 参考音频对应的文本
  prompt_lang: ja
  text_lang: ja
  split_method: cut5
  speed_factor: 1.0
```

Select another character prompt with:

```env
HUMANCHAT_CHARACTER_PATH="characters/nanami.yaml"
```

## Voice

File transcription defaults to Bailian Qwen ASR. Its key is independent of the chat
key; an empty STT key leaves typing available and does not enable transcription:

```env
HUMANCHAT_STT_PROVIDER="dashscope"
HUMANCHAT_STT_API_KEY=""
HUMANCHAT_STT_MODEL="qwen3-asr-flash"
HUMANCHAT_STT_BASE_URL=""
HUMANCHAT_STT_TIMEOUT_SECONDS="60"
HUMANCHAT_STT_MAX_AUDIO_BYTES="26214400"
```

An empty STT base URL uses the China Bailian compatible endpoint for `dashscope`.
To use the multipart OpenAI transcription protocol instead, explicitly set
`HUMANCHAT_STT_PROVIDER="openai"`, a matching model such as `whisper-1`, and the
appropriate API key/base URL. The two providers do not share an audio request format.

Bailian's inline audio payload has a 10 MiB base64 limit. For this provider, the effective
raw upload limit is capped at 7 MiB (or a smaller configured value); the capabilities API
returns that effective limit so the browser and backend apply the same constraint.

Speech synthesis uses a GPT-SoVITS-compatible service:

```env
HUMANCHAT_TTS_SERVICE_URL="http://127.0.0.1:9880"
HUMANCHAT_TTS_AUTO_START="false"
```

`TTS_AUTO_START=false` does not disable speech synthesis. HumanChat still calls a service
that is already running at `TTS_SERVICE_URL`. Set it to `true` only when this process should
start and own a local GPT-SoVITS service, then also configure `GPT_SOVITS_DIR`,
`GPT_SOVITS_PYTHON`, and `GPT_SOVITS_API_SCRIPT`.

Loopback speech endpoints such as `localhost` and `127.0.0.1` bypass system HTTP proxies;
remote provider URLs continue to honor the standard proxy environment.

Assistant hands-free input is separate from file transcription. See the
[local speaker setup and measurement notes](docs/assistant-voice.md) for the
optional model and the current voice-acceptance limits.

The Web client can record the browser microphone, upload an existing audio file, place the
transcription in the composer for review, and play synthesized audio for assistant messages.

## Conversation State

Short-term conversation state is owned by the LangGraph checkpointer. The session id is
used as the Graph `thread_id`.

```env
HUMANCHAT_CHECKPOINT_BACKEND="sqlite"
HUMANCHAT_CHECKPOINT_ALLOW_MEMORY_FALLBACK="false"
HUMANCHAT_CHECKPOINT_PATH="data/checkpoints/langgraph.sqlite"
HUMANCHAT_SESSION_DIR="data/sessions"
```

SQLite is persistent across backend restarts. Memory fallback is opt-in because it cannot
recover a conversation after process exit.

The current HTTP turn coordinator is process-local. Run one backend worker for this
single-user application; persistent checkpoints alone do not provide multi-worker locking
or automatic resumption of provider calls interrupted by a process crash.

## Long-Term Memory

Long-term memory follows this dependency direction:

```text
Before reply: Graph -> ContextBuilder -> hybrid recall -> task usefulness -> request budget
After reply:  Application -> durable job -> formation/review -> MemoryService -> Repository
                                                           -> SQLite / LangGraph Store
Search projection: SQLite FTS5 + sqlite-vec, or PostgreSQL FTS + pgvector HNSW
```

```env
HUMANCHAT_MEMORY_EXTRACTION_ENABLED="true"
HUMANCHAT_MEMORY_USER_ID="default"
HUMANCHAT_MEMORY_BACKEND="sqlite"
HUMANCHAT_MEMORY_PATH="data/memory/user_profile.sqlite"
```

Available backends are `sqlite`, `memory`, and `postgres`. Postgres also requires:

```env
HUMANCHAT_MEMORY_POSTGRES_URI="postgresql://..."
```

Completed replies register background memory jobs. New user messages are evidence;
previous messages only provide interpretation context. Extraction and semantic review
produce constrained, version-checked operations. Repeating a durable plan does not repeat
the write. Changes retain history; corrections revoke errors; explicit deletion removes
the record payload and its memory index projection.

Saving has no confirmation dialog, progress phase or saved-count event. Tool confirmation
is unchanged. Automatic maintenance is eventually consistent: an immediate next turn may
arrive before the background write finishes.

Retrieval combines indexed lexical search and real semantic embeddings. Local lexical ranking
uses FTS5 BM25; production vector search uses pgvector HNSW. The two bounded result lists are
merged with reciprocal-rank fusion before task applicability is judged. Only selected parent
IDs are read from canonical storage, and those references are rechecked when the final model
request is assembled. Explicit `scope=全局` rules reserve a bounded part of the candidate window;
lexical and semantic answer recall use the resolved request. Bounded recent conversation is
passed separately to judge candidate applicability. All answer-recall channels share one final candidate limit, so applicability input no
longer grows with the total number of current memories.

```env
HUMANCHAT_MEMORY_SEMANTIC_ENABLED="true"
HUMANCHAT_MEMORY_EMBEDDING_MODEL="text-embedding-v4"
HUMANCHAT_MEMORY_EMBEDDING_BASE_URL=""
HUMANCHAT_MEMORY_EMBEDDING_API_KEY=""
HUMANCHAT_MEMORY_PROCESSING_TOKENS="16000"
HUMANCHAT_MEMORY_OUTPUT_TOKENS="4096"
HUMANCHAT_MEMORY_CANDIDATE_LIMIT="8"
HUMANCHAT_MEMORY_RECALL_LIMIT="24"
HUMANCHAT_MEMORY_HISTORY_TOKENS="3000"
HUMANCHAT_CHAT_CONTEXT_TOKENS="32000"
HUMANCHAT_CHAT_OUTPUT_TOKENS="2048"
```

Empty embedding URL/key reuse the configured chat endpoint/key. Use a provider-compatible
embedding model; requests cost provider tokens. Explicitly disabling semantic retrieval is
a degraded lexical-only mode, not equivalent semantic behavior. The tokenizer budget is
a conservative proxy, not the provider's exact token count. Size it below the actual model
Incomplete or unavailable semantic recall can defer automatic additions rather than treating
an empty result as proof that a record does not already exist.
Memory model calls use JSON mode, schema validation and a separate output limit. For the
current Qwen provider they explicitly disable thinking so reasoning cannot consume the
whole structured-output allowance; choose a model that supports this mode.

SQLite is the default canonical backend. The matching `.search.sqlite` and `.jobs.sqlite`
files beside the configured memory path contain the bounded memory index projection and durable
maintenance jobs. Canonical writes update only the affected index entries; application
startup and idle workers never scan all canonical memory. Existing JSON memory files are
left untouched and are not migrated automatically. Durable jobs require persistent checkpoints.
Run only one backend worker. PostgreSQL requires the `vector` extension; its remote service
is not covered by local SQLite checks.

Memory maintenance is internal to the Agent. The Web UI has no memory-management
button or dialog, and the public API has no `/api/v1/memories` routes. Explicit
corrections, retractions and deletion requests can be
interpreted from conversation by the formation pipeline and executed through
`MemoryService.apply`, with the same evidence, version and idempotency checks as other
automatic operations. Ambiguous requests may be deferred; this is not a guarantee
that every natural-language deletion request is understood or executed immediately.

Only tool operations have an approval flow. Compatibility handling for legacy
memory-approval checkpoints has been removed; upgrading does not automatically
resume or discard those obsolete continuations. No stored conversations or memories
are deleted by this code cleanup.

Deleting long-term memory does not erase the original conversation, existing checkpoints,
backups or provider records. This is a single-user application, not an authenticated
multi-tenant service. Step-by-step implementation and remaining limits are recorded in
`资料/63` through `资料/78` (the numbered Markdown documents); `资料/79` records
the subsequent removal of manual management and obsolete approval compatibility.

## Tools And MCP

Both ReAct and plan steps start from the live `ToolRegistry`. Bundled tools
are bound explicitly in `tool_resources.py`: `ask_user`, `read` (files and directory
pages), `write`, `edit`, and `shell` only after a successful PowerShell probe.
Search file contents by reading relevant pages or using an available shell.
Relative paths use the current session's working directory. Reads are not
limited to that directory: the account's ordinary local read access applies,
minus protected paths. Do not assume arbitrary credential files are recognized.
Writes and edits require individual approval. Restricted built-ins have a
120-second execution limit, separate from the decision timeout. If a result
is uncertain, check the target before considering another attempt.

Planning and replanning receive the user's original request, its resolved
meaning and a snapshot of names and descriptions. There is no separate tool
embedding index. Explicit answers during a plan are available to subsequent
steps and replanning in that turn, not appended as long-term memory evidence.

Copy the example configuration if no local configuration exists. Both example
servers are disabled. In the local copy, set `enabled` to `true` only for the
servers you trust and configure their connections. Then enable MCP:

```powershell
Copy-Item config/mcp_servers.example.json config/mcp_servers.json
```

```env
HUMANCHAT_MCP_ENABLED="true"
HUMANCHAT_MCP_CONFIG_PATH="config/mcp_servers.json"
```

On Windows, install Microsoft's [MXC](https://github.com/microsoft/mxc) separately
for local stdio MCP and the restricted file/shell executors. Put the directory
containing `wxc-exec.exe` on the backend process's `PATH`. Restart the terminal
or IDE that launches HumanChat. From that same environment check
`where.exe wxc-exec.exe` and `wxc-exec.exe --probe` (tested with 1.2.0).
HumanChat does not install it or fall back to host execution. Without it,
local stdio discovery and restricted tools fail; text chat and address-based
MCP do not require MXC. File calls return errors with the original call ID if
MXC is missing. A directory added to a test process's PATH does not configure
the backend. The startup probe tries PowerShell 7 before Windows PowerShell
5.1. If neither succeeds, only `shell` is omitted. On 5.1 the session directory
is mounted as the process-local `HCWork:` drive; use
`(Get-Location).ProviderPath` for the physical path when calling native programs.

File workers keep Win32k disabled, including after a file grant. PowerShell
(including probes) and local stdio MCP (including discovery and retries)
can initialize Windows UI components and create windows inside the container.
This does not grant access to host windows, clipboard, input injection or
desktop controls. A one-call network or file grant cannot change this policy.

The disabled filesystem example needs an installed Node/npm distribution
including `npx.cmd` and `HUMANCHAT_MCP_FILESYSTEM_ROOT` set to an accessible
absolute directory. HumanChat uses the adjacent `node.exe` and
`node_modules/npm/bin/npx-cli.js`, not a general batch shell. Arguments do
not grant access. A working host command is not proof that the restricted
process can start. For example, Node resolving the script's real path may
require inaccessible parent directories. A server that supports it can
explicitly pass `--preserve-symlinks-main` to Node before its entry script.

On Windows, npm package shims locate `node.exe` again. Only the standard
`npx.cmd` selected by the backend's own PATH gets permission to list its
installation directory. This does not grant directory-wide file reads or
writes. A service-specific PATH pointing elsewhere cannot opt into this
permission. Direct Node scripts do not receive it either.

If Node reports `EPERM` resolving a parent of the npm entry point or its
modules, a compatible service can explicitly add the following to its
`connection` object. This changes how Node resolves symbolic links for that
service and its children; HumanChat does not set these options globally.

```json
"env": { "NODE_OPTIONS": "--preserve-symlinks-main --preserve-symlinks" }
```

For a Conda Python installation (including a virtual environment based on
it), the launcher grants read access to the installed `libssl-3-x64.dll`,
`libcrypto-3-x64.dll` and `ffi.dll` under that interpreter's `Library/bin`.
The Windows loader also needs to list that directory. Direct Conda launches
allow listing only that directory for these imports; a venv launcher already
lists its base tree. Neither grants read access to unrelated DLLs.

Enable only trusted local servers. Discovery and its possible retry start
the service before any tool approval. Its preset allows reading Desktop and
Documents, writing Downloads, and public outbound connections. Each approved
business call starts a fresh restricted service. Rejecting a call prevents
that invocation, not the earlier discovery. Remote servers use their own
transport and do not run under this local policy.

Local tools are ready first. Enabled MCP servers publish into the same running registry
as each finishes; a failed connection is retried once after ten seconds. Tool names are prefixed with the server
name and sensitive argument keys are redacted for review. Every MCP business call
requires approval, even with `readOnlyHint` or `requires_confirmation: false`.
Remove the obsolete `read_only` key from both `default_policy` and `tool_policies`
before enabling MCP. The entire configuration is validated, including disabled servers.

## Current Migration State

Completed:

1. FastAPI process foundation and managed application lifespan.
2. Application-owned resources and removal of the obsolete CLI/audio execution path.
3. Session/history APIs, SSE conversation turns, cooperative cancellation, and LangGraph
   interrupts alongside live per-item approvals and questions.
4. A compact React frontend with session navigation, streaming replies, cancellation,
   review dialogs, and responsive mobile layout.
5. Browser-based recording, audio-file transcription, per-message speech playback, and
   optional automatic reading without server-side device access.

Next:

1. Authentication and multi-user isolation when the project starts serving multiple users.
2. Broader automated coverage and deployment automation as the product surface grows.
