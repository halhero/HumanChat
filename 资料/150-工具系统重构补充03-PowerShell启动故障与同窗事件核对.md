# 补充 03：PowerShell启动故障与同窗事件核对

起点 0f9cf97。Windows 26H2 26300.10251，会话 5，wxc-exec.exe 文件版本 1.2.0，产品版本 1.2.0+d666552e。--probe 返回 base-container、支持 deniedPaths，无告警。未更改机器配置、正式权限或执行入口。

## 复现方式与记录

在验证进程内逐个限定 candidates，只使用 SandboxExecutor.select_powershell 的固定版本查询，沿 PowerShell.argv、run、原 MXC 配置执行。旁路观察 CompletedProcess 后仍调用原诊断函数。不加载任何模型命令。宿主本地时间 2026-12-28 21:32:28 至 21:32:29，各候选均为 0xC0000142，stdout 均为空，未选中解释器。

| 程序绝对路径 | PID | 标准错误摘要 |
| --- | --- | --- |
| C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1221-1159-0_26.1221.1159.0_x64__3k8sg7r9htsxt\dependencies\native\powershell\pwsh.exe | 8540 | 7.7.0，打包路径，MXC 提示 MSIX 不支持 |
| D:\powerShell7\pwsh.exe | 6556 | 7.6.1，STATUS_DLL_INIT_FAILED，提示可能与 UI 限制有关 |
| C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe | 24124 | Windows PowerShell 5.1，文件版本 10.0.26100.9949，同样 DLL 初始化失败 |

Get-WinEvent 按同一时段核对 Security-Mitigations KernelMode、UserMode、Win32k Operational、Application、System。三个解释器的路径及 PID 均有 Microsoft-Windows-Security-Mitigations 事件 10：系统阻止对 Win32k.sys 的调用。同期也有三个 conhost 事件。没有取得指明具体失败 DLL 的对应事件。

## 能判定什么

[MXC 配置说明](https://github.com/microsoft/mxc/blob/v1.2.0/docs/schema.md)和[启动诊断](https://github.com/microsoft/mxc/blob/v1.2.0/src/mxc-sdk/src/backends/process_container/common/launch_diagnostics.rs)与日志一致：禁用 UI 会阻挡这类系统调用。日志证实确有拦截，不能单凭退出码或事件证明唯一原因。当前会话不是与真实用户桌面和数据分离的受控测试环境，未测试 ui.disable=false；该变化会取消 Win32k 系统调用禁令，不能作为普通兼容性修复落地。未启用桌面、剪贴板，未更换宿主执行方式。

`python -m pytest tests/test_powershell.py tests/test_sandbox.py -q`：10 通过。PowerShell 的语法、探测与错误分支包含模拟；受限 Python 文件/进程测试为实机。它们不证明 PowerShell 的实际命令、引号/空格/多行、执行超时、操作审批后运行、越权写入、单次公网及下次回收都已通过。未尝试触碰真实剪贴板或桌面。

接续：保持 Q-018 禁用，先在独立测试环境固定其他条件完成对照，确认失败模块及是否有原权限内的兼容路径。若需扩权仍应先单独决策。

## 独立评审

处置合规，实机验收仍受阻。独立核查代码行为和诊断边界，未自行重跑或验证原始事件。待独立环境；按方案继续 04、05。
