# 170 沙箱剩余修改 06：修复Miniconda服务的原生依赖读取

接续 76d408c 和资料 167、169。用户已授权修复此前受阻的 DLL 读取。本次覆盖旧结论中的 Miniconda 一项，不改写当时的测试记录。

## 失败根因

服务进程已能初始化 USER32，也能读取 _ssl.pyd；动态加载器还要打开它依赖的 DLL。Miniconda 把 OpenSSL 和 libffi 放在基础解释器的 Library/bin，原策略只读 Lib、DLLs 及解释器根下指定文件。即使 PATH 指向正确，实际打开依赖仍被拒绝。FastMCP 在加载 Python 模块时就退出，SDK 看不到工具，重复发现不能修复这个原因。

## 实现及边界

`human_chat/tool_permissions.py` 的 `_python_dependencies` 先沿原有 pyvenv.cfg 解析基础解释器。存在 `conda-meta/history` 时，仅将该基础目录下实际存在的 `Library/bin/libssl-3-x64.dll`、`libcrypto-3-x64.dll`、`ffi.dll` 加入原有依赖清单。由 `stdio_policy` 统一赋予只读权限并校验禁止路径和链接。未新增用户开关，不按宿主解释器或服务参数授权，未增加目录读写、系统环境变量、重试和宿主回退。

`tests/test_stdio_connection.py` 通过在普通 Python 与 Conda 两种模拟安装中放置同名文件，验证基础解释器和虚拟环境都能正确区分；检查目录及无关 DLL 没有被放行。README 同步说明。独立只读复审未发现阻塞。

## 实机证据

- Windows、MXC 1.2.0、原 Miniconda 3.13.12 虚拟环境。原始 `tests/test_tool_provider.py::test_local_stdio_mcp_adapter_discovers_and_invokes_real_proxy` 无修改通过，验证 echo.text、必须审批、transport-verified、原调用 ID stdio。
- 受限进程实际导入 _ssl、_hashlib、_ctypes 和 pywintypes 成功，三份 DLL 可读取，同级 zstd.dll 返回 PermissionError 13。仅给服务保留 System32 搜索路径仍能导入，未靠扩展 PATH 解决读权限。
- 临时受控服务和固定模型经真实应用、会话、审核、FastMCP 和执行器。发现后进程累计启动 1 次，批准 a 后 2 次，拒绝 b 后仍 2 次，批准 c 后 3 次。只收到 a 和 c，三次退出与临时目录回收均核实。
- 仅验证进程使用本地 MXC 目录和已有语音依赖，pytest 用独立临时根。用上述解释器实际运行 python -m human_chat.api，临时回环端口的 / 与 /openapi.json 均为 200，已关闭测试进程。未在真实用户配置上点击启动或调用外部服务。

## 最终回归

| 命令 | 本批结果 |
| --- | --- |
| `python -m pytest -q tests/test_tool_permissions.py tests/test_powershell.py tests/test_file_worker.py tests/test_execution_calls.py` | 63 通过 |
| `python -m pytest -q tests/test_stdio_connection.py tests/test_mcp_sandbox.py tests/test_tool_provider.py tests/test_mcp_results.py` | 40 通过 |
| `python -m pytest -q` | **307 通过，无失败，180.65 秒** |
| `pnpm --dir web build` | 通过 |
| `git diff --check` | 通过 |

这些数字来自独立运行，不相加。日常终端的默认 Python 缺少 langchain 和 tree_sitter_powershell，且 PATH 未包含 MXC。验证使用已安装依赖的解释器，未修改系统 PATH。标准 Windows npx 入口和独立授权的公网、局域网、外部主动入站测试端仍缺失；实机验证范围见 167、168。
