# 172 沙箱剩余修改 08：默认npx安装目录列名与PyCharm启动验收

接续 `7b80f90` 和资料 167、168、171。范围为本机 Node/npm 部署、Windows 标准 npx 离线服务、实际 IDE 启动与网络证据复核。不改用户 MCP 服务、语言模型、审批方式、文件工具、网络策略或 PyCharm 项目文件。

## 一、为什么安装 npx 后仍然失败

本机使用 Node.js 官方 Windows x64 压缩包，核对官方 SHA-256 和 OpenJS Foundation 的有效签名后安装在用户程序目录，加入用户 PATH。新进程检测到 Node.js 24.24.0、npm/npx 11.21.3、MXC 1.2.0。HumanChat 不负责安装，不在程序中写死本机路径。

验收使用本地构造的无依赖 npm 包 `hc-offline-echo`，离线安装到临时测试项目，禁用安装脚本。它通过标准输入输出发布 `echo.text`，并记录每次服务启动的 PID、临时目录和业务调用次数。不使用真实第三方服务器。普通 npx 能列出工具，但受限运行有两个独立条件：

1. **Node 解析入口及模块。** 默认路径解析在 `lstat C:\Users` 失败。只保留主入口链接时，模块解析仍失败。本次仅在测试服务的 `connection.env` 中设置 `NODE_OPTIONS` 为 `--preserve-symlinks-main --preserve-symlinks`，未改变宿主或其他服务的 Node 行为。参数可能改变模块解析，按服务选择，不默认注入。
2. **npm 再次查找解释器。** 标准 `npx.cmd` 经原有 `_service_command` 选择同目录 `node.exe` 和 `node_modules/npm/bin/npx-cli.js`。这还不是业务进程。npm 生成的启动脚本会再次查找 node。原规则能看到 node.exe，却不能列出安装目录。即使 PATH 指向正确位置，子进程按名称启动也失败，指定完整路径仍报拒绝访问。旧规则下，正式应用完成一次重试后仍未发布服务，业务启动为零。

相同包、参数、目录和原文件内容权限下，仅增加该安装目录的列名权限，工具才正常发布。反向对照：只加列名、不填写上述 Node 参数，当前机器仍在入口解析失败。两项不能相互代替。

## 二、为什么只认后端默认安装

本次批准的范围是不让服务自己决定额外列出哪个目录。决策仍在 `human_chat/tool_permissions.py::stdio_policy`，未新增启动器或授权渠道。

- 仅在 `_service_command` 已确认标准 npx 布局并给出 npm 依赖目录时进入。后端按自身 PATH 查找 `npx.cmd`，不读取该服务提供的 PATH 作为授权依据。普通 Node 脚本不进入这一判断。
- 初版直接比较路径字符串，独立复审发现目录联接和大小写可能造成误判。实机创建联接验证同一安装有两个路径。最终解析默认入口，使用 `samefile` 比对目录的实际身份。维护者更换系统默认安装后重启启动程序即可，不需要修改源码。
- 仅向原 `enumerate_only` 提供安装目录，由现有策略检查禁止路径，交给 `mxc_config` 写入 `enumeratePaths`。不扩大读取、写入、网络、其他父目录权限，不为任意批处理新增启动能力。通过真实 npx 子进程确认能列出同级 `npm.cmd`，但打开其内容返回 `EPERM`。
- `tests/test_stdio_connection.py` 保护无默认安装、服务自选另一安装、真实目录联接指向默认安装、直接 node.exe 等情况；保留原参数边界、链接拒绝和临时目录检查。README 给出按服务使用的显式参数。未启用默认关闭的示例。

## 三、正式入口和实机证据

受控模型只用于产生确定的调用；正式会话、审批、SDK、Windows MXC、npm 及服务均真实运行。使用临时配置和会话，将离线包置于系统实际下载目录下的临时子目录，工作路径及参数包含空格。

| 阶段 | 服务启动累计 | 业务请求累计 |
| --- | ---: | ---: |
| 发现 | 1 | 0 |
| 批准 A | 2 | 1 |
| 拒绝 B | 2 | 1 |
| 批准 C | 3 | 2 |

仅收到 A、C。每个阶段核对独立 PID 已退出、TEMP/TMP/TMPDIR 及启动目录已回收，拒绝 B 没有额外业务进程。未将离线回显服务的结果外推到任意联网下载包。

## 四、PyCharm 路径与网络范围

- Windows 用户 PATH 与已经运行的启动程序不是同一份环境。第一次通过 PyCharm 运行 API，解释器正确，确认启动后仅 4 个工具；日志显示两个 PowerShell 候选都找不到 wxc-exec.exe。关闭这次打开的 IDE，使用系统重新生成的用户环境打开同一项目，再通过运行按钮启动。确认监听进程的父进程是 PyCharm、解释器为 Conda humanchat、入口为 `human_chat/api/__main__.py`。首页及设置接口为 200，确认前 running=false，空变更确认后健康检查为 200，工具数为 5，刷新后 running=true。没有强制开启用户的 MCP 配置。
- 相同用户环境下，另开隔离会话核对 `write` 执行前文件不存在、只批准一次，`read` 从磁盘读回原中文。使用固定模型，不向日常会话追加测试消息。
- 网络矩阵沿用资料 168。五类策略的宿主回环阻断由真实本机监听端与回归核对。用户确认没有独立授权端点，公网出站、局域网、外部主动入站三列仍为未验证。没有扫描网络、修改防火墙或使用第三方网站替代受控端点。

## 五、最终回归

- 受影响的测试：`python -m pytest -q tests/test_stdio_connection.py::test_only_npx_shim_selects_its_node_cli_without_shell`。新增断言在修改前因缺少列名配置失败，修正和加入目录联接覆盖后均通过。
- Windows，Python 3.13.12，MXC 1.2.0。独立复审提出的路径判断问题修正后通过复核，重新完成真实 npx 发现、批准、拒绝和回收验证。最终版本在新用户环境执行 `python -X utf8 -m pytest -p no:cacheprovider -q -rs --show-capture=no --tb=short`，使用独立临时测试根：**307 通过，158.94 秒**。
- `pnpm --dir web build`：TypeScript 和 Vite 构建通过，1833 个模块。本批没有改前端源文件。
- 本机安装目录、离线包、真实配置和 PyCharm 解释器设置均不提交。
