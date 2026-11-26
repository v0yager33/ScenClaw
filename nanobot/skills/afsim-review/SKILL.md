---
name: afsim-review
description: 按需审查模型生成的 AFSIM 想定，定位本地 mission/Mystic/Warlock 与手册，按授权进行 mission 校验、Mystic AER 回放或 Warlock 交互运行观察。用于 AFSIM 生成后复验、.evt 断言、.aer 回放及 GUI 核对；不自动启动 GUI，不改变既有默认生成链路。
metadata:
  nanobot:
    always: false
    requires: {}
---

# AFSIM 生成与运行审查

按目标选择工具，区分静态检查、运行证据和 GUI 观察。将本 Skill 作为
nanobot 内置的按需知识：从技能 summary 定位并 read 本文及所需引用。
不要声称它已自动注入代码级模型的提示词或接入其资料检索；本包不修改工具后端。

## 1. 锁定目标与授权

- 将用户需求、COA、实体/阵营/时长及验收条款作为只读来源；缺参数或歧义时明确未确认，
  不自行选候选，不修改来源去迁就代码，不套固定规模场景或装备性能。
- 按目标选择 `mission`（batch 校验）、`warlock`（interactive 运行观察）、
  `mystic`（recorded 回放）；可先 mission 再进行所请求的 GUI 步骤，不能互相冒充证据。
- 仅在请求包含运行授权时运行仿真；GUI 还须用户明确要求或批准。
  不把“生成/检查代码”视为启动外部程序的授权。
- 所有命令经过现有 exec/workspace/sandbox guard。外部 exe 被阻止时报告 `blocked`；
  不修改权限、配置、环境或 AGENTS，不绕过 guard，不改用其他启动器。
  安装目录的只读定位也不授予越界读取其他文件的权限。

## 2. 只读定位安装与手册

通过允许的 Python 解释器运行本包 `scripts/discover_afsim.py`，先用 `--help` 看参数。
这只运行定位脚本，不是执行 mission 的 help，也不会启动任何发现的 exe。
传入当前用户提供的路径；未提供时读取下列五个同名用途的环境变量，其次有界 root/PATH：

| 参数 | 环境变量 | 含义 |
| --- | --- | --- |
| `--root` | `AFSIM_ROOT` | 本地安装根目录 |
| `--docs` | `AFSIM_DOCS` | 包含相对手册页的目录 |
| `--mission` | `AFSIM_MISSION_EXE` | mission 文件 |
| `--mystic` | `AFSIM_MYSTIC_EXE` | Mystic 文件 |
| `--warlock` | `AFSIM_WARLOCK_EXE` | Warlock 文件 |

- 读取 JSON 中各组件 `status/source/path/candidates`、docs 的手册清单/缺失项/版本。
  显式路径优先于环境变量；显式错误不得静默回退。
- 程序仅查 root 下 `bin`、root 自身、`swdev/BUILD/Release`、`build/Release`、
  `BUILD/Release`、`bin/Release` 的精确文件名；无结果才查显式 PATH 目录。
  不递归、不扫描全盘、不从 cwd 或脚本位置猜安装；忽略空/相对 PATH 项。
- 多个候选标为 `ambiguous`，要求用户通过相应参数明确选择，不能取第一项。
  有界搜索只能报告已搜索范围内的所有候选，不能断言不存在其他安装。
- 手册按已知相对文件名定位，版本仅从 HTML title 读取；未知版本如实写 `unknown`，
  不由目录名推断。手册缺失或版本不同，运行前核对对应版本的官方资料。
- `found` 仅指文件存在，不验证可执行性、插件、依赖、授权或运行版本。
  退出码 0 表示三个程序和所列手册均定位；1 表示缺失/部分/歧义；2 表示错误或超限。
  JSON 受大小限制；PATH 超限需显式提供程序，不输出其他环境变量。

## 3. 生成与模型修改

沿用 `nl_to_afsim` 的正式 `generation_mode`，不要新增别名或改变默认值：

| 模式 | 用法 |
| --- | --- |
| `ir_compile`（默认） | 模型抽取/修改 ScenarioIR，确定性编译；修复 IR 再编译，不补丁改渲染文本 |
| `llm_direct` | 模型从需求直接编写 AFSIM，经代码级校验/精确 patch |
| `llm_from_ir` | 先抽取 IR，再由模型编写 AFSIM，经代码级校验/精确 patch |

只在任务要求模型写源代码时显式选择 LLM 模式。代码后端限单文件、无 include、无 network；
不要借 Warlock 添加 DIS/XIO 或插件网络来突破该边界。结构化 COA 交接仍沿用旧入口，
不擅自把所有任务切换为新模式。需要其他编程资料时按任务另行 read，不预称已加载。

每次源/IR 修改都由模型提出可审计 patch，保留差异并对当前版本重新做静态与授权运行校验。
不要用定位脚本生成源、用字符串替换“修好”验收结果、降低断言或隐去能力缺口。
使用新版本的独立输出目录；为本次请求选择新录制文件名，避免覆盖旧输出和陈旧证据。

## 4. mission 校验

- 先检查当前源的语法、引用、只读需求一致性，记录代码版本/hash 和静态检查范围。
- LLM 代码后端的 `runtime_validate=true` 需要用户授权，且必须由 host 预先提供
  `AFSIM_MISSION_EXE`。定位到 PATH/root 中 mission 不等于该 host 变量已配置；
  未配置时报告 blocked/未运行，不自行写环境或改后端配置。
- 使用已确认的 mission 文件和当前想定路径构成独立 argv，经 exec guard 执行，
  正确引用空格/Unicode 路径、设当前版本工作目录与有限超时。不得在本 Skill 中自动执行。
- 核对退出码、完成标记、错误/脚本异常、超时以及源文件未变。
  检查 fresh `.evt` 的平台、传感器、时刻与数量等请求断言；代码后端的事件契约使用
  当前版本下 `output/events.evt`，其他入口按其真实输出约定核对。
- 退出码为零、静态高分、生成日志或模型自述都不单独证明需求满足。
  每次 patch 后旧验证失效；保留失败证据，不重用上轮 `.evt` 或 `.aer`。

## 5. 选择 GUI 分支

- **Mystic 回放**：read [references/mystic.md](references/mystic.md)。
  在请求需要录制时由模型为当前源添加/修改 `event_pipe`，复验并生成 fresh `.aer`。
  `.evt` 是文本断言证据，`.aer` 是二进制回放证据，不是同一证据，也不是 DIS 录制。
- **Warlock 交互运行**：read [references/warlock.md](references/warlock.md)。
  加载当前 `.txt` 进行实时仿真，不把它当成 Mystic 的 AER 播放器或通用远程客户端。
- 启动进程不算 GUI 加载/运行/回放通过。通过真实 GUI 工具观察文件加载、仿真时间推进、
  请求平台/轨迹/事件及错误；记录看到的内容与未核对项。
- 没有可用 GUI 工具时，给出引用中的人工核对点，标 `manual_only`、GUI 未验证。
  不因截图缺失猜测按钮已点击或自动宣称观察通过。

## 6. 简短交付

分别报告生成路径/版本、静态结果、mission 运行及 `.evt` 断言、`.aer` 路径和
Mystic/Warlock 的 observed/manual_only/blocked/not_run 状态。注明实际运行版本是否验证，
列出能力缺口、缺失组件与未确认项。只对当前版本真实证据声明成功。
