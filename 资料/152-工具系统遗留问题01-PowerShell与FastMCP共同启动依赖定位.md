# PowerShell与FastMCP共同启动依赖定位

基线 97adc33。原问题 1、2。Windows 26300，现有交互会话 5，签名 MXC 1.2.0，--probe 为 base-container，支持 deny、enumerate，未要求 DACL 补充。仅本批验证子进程临时加入验证目录。无隔离测试桌面，所有探针使用 ui.disable=true，未改变系统设置、安装依赖或调用模型。

## 先定位加载阶段

1. 固定临时工作区，沿 SandboxExecutor.select_powershell → PowerShell.argv → run，按版本逐个限制 candidates。命令为固定版本查询，参数 -NoLogo -NoProfile -NonInteractive -EncodedCommand。沿用 _builtin_config 的 SYSTEMROOT、LOCALAPPDATA、USERPROFILE、PATH、PATHEXT、COMSPEC、WINDIR、PROGRAMFILES、PROGRAMFILES(X86)、PROGRAMDATA、APPDATA、PSMODULEPATH 及独立 TEMP、TMP、TMPDIR。23:22:26 打包 7.7.0（PID 26860）、独立 7.6.1（18076）和系统 5.1（14912）全部 0xC0000142，stdout 为零。存在进程，未到达版本输出。打包入口另有已知 MSIX 限制。
2. 同一 Python 3.13.12 虚拟环境，MCP 1.30.0、pywin32 312。每个样例独立通过 sandboxed_connection 启动，只用 SDK 默认环境名和三项临时变量，不注入个人目录。23:21:07–10 Python 基本输出成功，直接 import pywintypes（10216）、import mcp.os.win32.utilities（15048）、from mcp.server.fastmcp import FastMCP（6328）依次退出 1，均止于 pywintypes 的原生 DLL 初始化。服务还未完成握手。
3. 用 .NET PEReader 只读这台机器上三份文件的 ImportTableDirectory：独立 pwsh.exe、系统 powershell.exe、pywintypes313.dll 均直接导入 USER32.dll。不是根据进程名字推断。另查 _ctypes.pyd 引用 ffi.dll，当前环境单独 import ctypes 报找不到模块；这条不是本次 FastMCP 报错栈。

## 单变量复现

同一 Python 使用 -I -S -X utf8，在两种预设下分别用 importlib.machinery.ExtensionFileLoader + module_from_spec，固定探针名 hc_probe，每个进程只改变待加载的系统 DLL 绝对路径。系统库不提供 Python 的 PyInit_hc_probe；到达“没有导出函数”表示已通过动态库装载，不能算作成功导入 Python 模块。退出状态不能代替读取探针结果。

| 2026-12-28 23:22:10–13 | stdio PID | 内置 shell 预设 PID | 两次观测 |
| --- | --- | --- | --- |
| kernel32 | 7624 | 7832 | 已加载，缺探针导出 |
| advapi32 | 26036 | 25996 | 已加载，缺探针导出 |
| user32 | 13800 | 5864 | DLL 初始化失败 |
| ole32 | 1756 | 2156 | 同上 |
| shell32 | 12904 | 15460 | 同上 |
| pywintypes313 | 23316 | 26832 | 同上 |

Get-WinEvent 核对 Security-Mitigations/KernelMode 事件 10，两个 user32 探针 PID、pywintypes 探针及三个版本查询 PID 都出现 Win32k 调用被阻止。结论比资料150更窄：不依赖业务参数、脚本、审批、MCP 握手即可在共同必需库上独立重现。未取得两份进程内部完整加载顺序，不能声称这是唯一失败模块。

## 复测与接续

`pytest tests/test_powershell.py tests/test_sandbox.py tests/test_tool_provider.py::test_local_stdio_mcp_adapter_discovers_and_invokes_real_proxy -q`：10 通过、原 FastMCP 1 失败（未注册），没有取消断言。保留 shell 不可用时禁用；不以通过的语法和受控进程测试替代真实 PowerShell 调用。两类工具的业务、超时与实际网络行为未放行。

目前没有在原权限内可证有效的参数或路径修补。下一步用隔离测试环境仅对可信 PowerShell 版本查询做 UI 限制单变量对照，FastMCP 另核不依赖该初始化链的受支持运行环境；不能在真实桌面取消限制，也不能把一方结果套给另一方。


## 独立评审

限定结论为共同依赖候选，两个原始进程内的首个失败库和唯一因果尚未证实。复核后的脱敏条件：探针父目录为每次新建的系统临时目录，子进程工作目录为其 workspaces/test，宿主验证进程 LOCALAPPDATA 指向临时根。stdio 将 _known_folder 固定为无映射，使用 SDK 传递的 APPDATA、HOMEDRIVE、HOMEPATH、LOCALAPPDATA、PATH、PATHEXT、PROCESSOR_ARCHITECTURE、SYSTEMDRIVE、SYSTEMROOT、TEMP、USERNAME、USERPROFILE，独立覆盖 TEMP/TMP/TMPDIR。固定库路径为 System32 的对应文件或虚拟环境 Lib/site-packages/pywin32_system32 中的对应文件。没有记录变量值。未发现可在本批权限内直接修复的参数错误。
