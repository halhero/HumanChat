# 166 沙箱剩余修改 02：校正PowerShell工作位置与正式调用

承接 d1481b4。启动版本正确，不等于执行位置和结果可靠。正式入口为 open_human_chat_application → open_tool_registry → select_powershell → 业务审批 → SandboxExecutor.execute。

## 日常路径和验证路径

本次普通终端的 where.exe wxc-exec.exe 无结果，裸命令 --probe 找不到。后端两个入口均未命中。隔离会话中普通消息完成、模型未见 shell、批准写入仍报找不到执行器且目标不存在，stdio 在启动前失败。未改系统 PATH，未触碰 IDE 的设置。

仅在验证子进程把仓库下 `.validation-tools-00/package/bin/x64` 加入 PATH。文件版本 1.2.0+d666552e，--probe 为 base-container、无警告。受控模型走正式应用，看到 ask_user、read、write、edit、shell；批准写入后再读得到 1: probe。该验证路径不随仓库分发。

## 发现与修正

- PowerShell 5.1.26100.10248 子进程的 CurrentDirectory 正确，但 Get-Location 退到盘根。直接 Set-Location 的异常链显示 NormalizeThePath 检查私有父目录时被拒。5.1 现在只把本次授权目录挂为进程内 HCWork:，不授权父目录。模型说明区分逻辑盘与原生程序需要的 ProviderPath。5.1 首次模块进度曾经污染错误流，只关进度，不吞错误。
- 探测和每次业务命令共用同一前缀，校验实际 ProviderPath 和进程目录；不一致则停止。探测即使退出码 0 也不能携带错误流。测试的临时 LOCALAPPDATA 曾导致 7 的 Temp 盘指向不存在的系统路径，因此真实命令测试用系统本地目录，工作区单独隔离，并禁止真实会话目录。
- 测试命令：pytest -q tests/test_powershell.py，8 通过。ReAct 和计划步骤由固定模型输出，经会话审批核对原命令和目录，真实解释器处理引号、空格、中文、多行和相对路径；每次只写入一行。另以 5.1 单独运行两条路径均通过。模拟不可用候选的测试不是实机解释器证据。
- 实机另测 7.7.0、D 盘的 7.6.1、首候选启动失败后回退 5.1：只读和搜索管道免审，拒绝重定向无文件，未声明的追加仍送审，批准只追加一行，Write-Error 后即使退出码 0 仍报错。120 秒实际超时另见 04。独立评审提出的逻辑盘说明、真实目录隔离和回退覆盖已修正，复审无阻塞。
