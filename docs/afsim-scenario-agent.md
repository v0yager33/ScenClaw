# AFSIM 想定生成 Agent 使用说明

ScenClaw 在 nanobot 之上增加了一套 AFSIM 想定生成工具，把作战规划转换成可交给 `mission.exe` 运行的 AFSIM 2.9 想定项目。它有两条入口：

| 入口 | 输入 | 核心工具 | 是否需要大模型 |
|---|---|---|---|
| 自然语言 | 一段中文或英文的作战描述 | `nl_to_afsim` | 需要（DeepSeek 兼容接口） |
| 结构化 COA | MissionOrch-LC 输出的 COA Markdown | `afsim_agent_loop` | `classic` 不需要，其余模式需要（DeepSeek 兼容接口） |

自然语言入口的流程是：大模型只负责把需求抽取成强类型的 `ScenarioIR`，每个候选 IR 都要经过 Pydantic schema、编译器能力白名单和 AFSIM 静态 lint 检查，报错回灌给模型做有限轮修复（extract → repair → refine）；最后由 AFSIM 想定编译器（AFSIM Scenario Compiler）渲染成 AFSIM 文本。修复发生在 IR 上，不直接修改生成的文本，所以同一份 IR 每次编译的结果逐字节一致。

## 1. 环境准备

```bash
cd ScenClaw
uv venv .venv
uv pip install --python .venv/bin/python -r pyproject.toml
# 国内网络可加: --index-url https://mirrors.aliyun.com/pypi/simple/
```

大模型通过以下环境变量配置，密钥只放在环境变量里，不要写进代码或配置文件：

| 变量 | 作用 | 默认值 |
|---|---|---|
| `DEEPSEEK_API_KEY` | API 密钥（必填） | 无 |
| `DEEPSEEK_BASE_URL` | OpenAI 兼容接口地址 | `https://api.deepseek.com` |
| `DEEPSEEK_MODEL` | 模型名 | `deepseek-chat` |

```bash
export DEEPSEEK_API_KEY=sk-...
export DEEPSEEK_MODEL=deepseek-flash
```

## 2. 命令行：一句话生成想定

`run_nl_to_afsim.py` 是最小可用入口，不需要完整启动 nanobot。

```bash
.venv/bin/python run_nl_to_afsim.py "8v8超视距空战想定。蓝方8架歼-16分为蓝一编队、蓝二编队,每编队1架长机+3架僚机,自西向东推进,高度9000米,速度250米/秒,编队内间隔约3公里,两编队南北相距约20公里,每架挂4枚中远程空空导弹,雷达探测距离150公里。红方8架同级多用途战斗机分为红一编队、红二编队(各1长机3僚机),自东向西迎头推进,参数与蓝方相同。双方初始相距约240公里。相距约100公里时蓝方开火,蓝一对红一、蓝二对红二一对一分配目标,红方约30秒后还击。断言:各编队长机须探测到对方编队长机。仿真时长1小时。" \
  -o output/air_8v8 --scenario-id air_8v8_bvr --duration 3600 \
  --rounds 4 --max-tokens 32768 --timeout 600 \
  --ir-out output/air_8v8_ir.json
```

| 参数 | 含义 | 默认值 |
|---|---|---|
| `request` | 自然语言作战规划 | 必填 |
| `-o, --output` | 想定项目根目录 | `generated_scenario` |
| `--center-lat` / `--center-lon` | 战区中心经纬度，用于锚定生成的位置 | `27.5` / `122.5` |
| `--duration` | 任务时长（秒） | `3600` |
| `--scenario-id` | 想定标识 | 由模型生成 |
| `--rounds` | IR 最大修复轮数 | `4` |
| `--max-tokens` | 单次调用的输出预算，推理模型的思维链也计入 | `8192` |
| `--timeout` | 单次调用超时（秒） | `120` |
| `--ir-out` | 同时导出 ScenarioIR JSON | 不导出 |

平台数量多时要调大 `--max-tokens`。例如上面的 16 个平台，用 `deepseek-flash` 时 8192 不够，输出会被截断；改成 32768 后 1 轮收敛。

### 输出内容

运行成功后终端会打印项目路径、文件列表、`main.txt` 行数、平台数、修复轮次和验证器评分，以及下面四类提示（有内容时才打印）：

| 提示 | 含义 |
|---|---|
| 表达不了的需求 | 需求里出现了编译器不支持的能力（见第 8 节），这部分不会被仿真 |
| 未经真机验证的能力 | 用到了已放行但没在 AFSIM 上实际跑过的能力 |
| 自动归一化 | 编译器自动修正的字段，例如按机型描述推断 `platform_type`、删掉 schema 未定义且值为空或与同级字段重复的字段 |
| 遗留合理性问题 | 语法合法但战术上可疑的地方 |

生成的项目目录：

```
output/air_8v8/
├── main.txt              # 入口文件, 传给 mission.exe
├── _common.txt           # 聚合 include
├── sensors/<type>.txt    # 每种传感器一个文件
├── weapons/<type>.txt    # 武器效应定义
├── platforms/<type>.txt  # 每种平台类型一个文件
├── event_output.txt      # 事件输出配置
├── scenario_single.txt   # 单文件等价版, 方便 diff
└── output/               # 运行时产物目录 (mission.log 等)
```

在装有 AFSIM 的机器上，进入项目根目录，把 `main.txt` 交给 AFSIM 的 `mission` 可执行程序运行；`mission.log` 和事件输出会写到 `output/` 下。

## 3. 修改 IR 后重新编译

想调整开火时间、航路点这类细节时，不必重新调用大模型：直接改导出的 IR，再通过 `scenario_compile` 调用 AFSIM 想定编译器。

```python
import asyncio, json
from nanobot.agent.tools.nl_scenario_planner import ScenarioCompileTool

raw = asyncio.run(ScenarioCompileTool().execute(
    scenario_ir_path="output/air_8v8_ir.json",
    output_path="output/air_8v8",
))
print(json.loads(raw)["validator"])
```

IR 顶层字段为 `scenario_id`、`mission`、`selected_coa`、`sensors`、`platforms`、`assertions`、`engagements`。例如修改 `engagements[*].fire_time_s` 就能调整各机开火时刻。

## 4. 在 nanobot agent 中对话调用

`nanobot/agent/tools/` 下的 AFSIM 工具由 nanobot 自动发现注册，`nanobot/skills/afsim-scenario/` 是对应的内置 skill。nanobot 自身的对话模型按 [`quick-start.md`](./quick-start.md) 配置即可。

注意：AFSIM 工具内部调用大模型时读取的是上面的 `DEEPSEEK_*` 环境变量，不读取 nanobot 的 provider 配置，所以启动前要先导出：

```bash
export DEEPSEEK_API_KEY=sk-...
export DEEPSEEK_MODEL=deepseek-flash
nanobot agent
```

之后在对话里直接描述需求，例如“用 nl_to_afsim 生成一个 4v4 空战想定，输出到 output/air_4v4，max_tokens 设为 32768”，agent 会调用相应工具并返回评分和修复记录。

## 5. Python 调用

```python
import asyncio, json
from nanobot.agent.tools.nl_scenario_planner import NLToAfsimTool

raw = asyncio.run(NLToAfsimTool().execute(
    request="两架歼-20在东海6000米高度巡逻，地面雷达站负责搜索预警",
    output_path="output/patrol",
    duration_s=3600,
    max_repair_rounds=4,
    max_tokens=16384,
    timeout_s=300,
    include_code=False,
))
result = json.loads(raw)
print(result["success"], result.get("validator"))
```

只想拿到 IR、不落地 AFSIM 文本时，用 `NLScenarioPlanTool`（工具名 `nl_scenario_plan`），参数与上面相同，只是没有 `output_path` 和 `include_code`。也可以绕过工具层直接使用 `ScenarioIRPlanner(llm=..., max_repair_rounds=..., max_tokens=..., audit_requirements=..., check_requirements=...)`。

两个工具默认开启需求核对轮（`audit_requirements=true`）：IR 通过全部通用检查后，再把代码推算的事实表（航点到达时刻与坐标、开火时斜距与结算结果（射手在开火同一秒遭到射击时才标注“可能打不出”，之后才被击毁的不标；实测旧版把后者也标上，20 发里 16 发带了错误标注）、双方初始最近距离、存活数）交给模型对照需求原文里的数值约束，满足则回确认标记，否则输出修正后的 IR，修正版仍按“合理性问题不增加”验收。修正版（或 refine 版）只是带了 schema 小错时会先补一次 repair，再坏才保留上一版；轮数已经用完时也会补这一次 repair。这一轮计入 `max_repair_rounds`；refine、repair 或核对轮在最后一轮才把问题清零、这一版又还没核对过时，额外补一轮核对，只补一次（实测 refine 用满轮数才清零，核对被跳过，`mission.assumptions` 里的战果描述没人对照事实表；另一次核对轮在末轮改写了击毁时序，改完的版本也没再核对）。extract 一轮就清零而轮数已用完（`max_repair_rounds=1`）时不补。结果见输出的 `requirements_audit`。直接构造 `ScenarioIRPlanner` 时默认关闭。

两个工具还默认开启需求条款核验（`check_requirements=true`）。拿到第一版合法 IR 后，再单独调用一次模型，把需求原文里写明数值的约束抽成固定类型的条款：双方初始距离、编队间隔、开火时段、分阶段开火、开火斜距、进入区域的时刻与存活、高度、速度、航点数量。模型只抽取、不计算，这次调用不计入 `max_repair_rounds`。需求只按阶段给出时段时（如“0-240 秒展开、240-540 秒争夺……”），提示会让模型把这些阶段用作分阶段开火的时段，以及到达、越线等动作的时段。之后每一版 IR 都由代码按匀速推算逐条核验，不满足的条款以“需求”开头排在合理性问题前面回灌 refine，报文直接给出修法所需的数字，例如应把双方拉开或移近多少 km、开火斜距落在包络内的时段、进区前航程和所需平均速度；进区时刻或开火时刻不满足时还给出离时段边界留有余量的目标（进区按当前平均速度换算成目标航程，开火离包络端点留 15 s 以上），避免下一轮改了航路又贴着边界滑出去。两条需求互相牵制时报文会点明：射击挪进限定时段会提前击毁要求进区时存活的平台，或射手只能在进区之前开火、推迟射击行不通时，建议改打别的目标；射手被限定了开火时段时，开火斜距只给时段内的包络时段，时段内进不了包络就列出时段内能进包络、计划里也还没被打掉的目标，挪进时段的建议同样按包络截取，分阶段开火缺时段时也会点出哪些射手只能在自己的时段内开火。按计划打不出的射击（射手或目标已先被击毁）同样核验开火斜距：前面的击毁一旦没生效，它就会在包络外开火。开火时刻晚于射手或目标航路终点的射击同样报为不满足包络：航路飞完后平台怎么飞不由 IR 决定，斜距没有保证，报文给出各自飞完的时刻。交战包络、射程这类距离按上限抽取，原文写“约 X”时边界取 X，不放宽成区间。核对轮提示里列出已由代码核验通过的条款，模型不必再推算。抽取出的条款见输出的 `requirement_checks`；条款不合法、选择器匹配不到平台或抽取失败时整条丢弃，并在 `requirement_notes` 里说明，不影响规划本身。extract 轮推理耗尽 `max_tokens` 时重问的那一次同样不计入轮数。

repair、refine 和核对轮的对话里都带着上一版完整 IR，提示要求只输出补丁 `{"__patch__": {...}}`（代码仍接受完整 IR），由代码合并后再走完整校验：对象按键合并，`null` 表示删键；`platforms`、`mission.platforms`、`engagements`、`assertions`、`sensors` 和 `platforms[].weapons` 按各自的 id 合并，元素写 `"__delete__": true` 表示删除，新 id 追加；其余列表整体替换；写成顶层键的嵌套列表（如 `mission_platforms` 或 `"mission.platforms"`）由代码折回 `mission.platforms` 再合并。补丁缺 id 或要删的 id 不存在时整份拒绝，按 repair 重问。原因是推理模型的思维链和正文共用 `max_tokens`：12v12 的完整 IR 有数万字，只改几处却整份重抄，正文常被截断。修订轮被截断时会催一次改用补丁，并要求少做逐条推演、问题多时先修一部分（实测催促里没有这句时，重问照样逐条推演，第二次又耗尽），这一次不计入轮数。模型正常收尾（`finish_reason=stop`）却漏写一两个闭合符时由代码补齐：结尾缺的补在末尾，中途漏写的（如列表没闭合就写了外层的 `}`）补在配不上的闭合符前面；补完仍不合法时改为把它换成栈顶该有的闭合符（实测 extract 在列表末尾把 `]` 写成了 `}`，补闭合符会让顶层提前闭合）；被截断的输出不补，以免把半截补丁当成完整补丁合并。每一版 `mission.platforms` 里的意图和 `platforms[]` 的位置或航路对不上时，代码在归一化之后以 `platforms[]` 为准同步意图并记入 `normalizations`（实测补丁只改航路、或把两处一起重写时把意图抄错，都会造成不一致；原先只在上一版两者一致时才同步，一次 repair 把意图航路缩写成一个点，下一版补全航路时漏改了挪过的初始位置，交付的 IR 里就对不上了）。提示词让意图只写 `platform_id`、`side`、`domain`、`type_hint`、`capabilities`，位置和航路只在 `platforms[]` 里写一次，由代码填进意图（实测 12v12 的 IR 里意图的位置和航路约占正文的五分之一）；补丁把 `position`、`heading_deg`、`sensors` 等物理平台字段或带 `position` 的航点写进 `mission.platforms` 时，代码先把它们挪到顶层 `platforms` 再合并（实测模型写完意图没闭合 `mission` 就接着写物理平台，`mission` 里出现两个 `platforms` 键，后一个覆盖前一个，整轮修改被 schema 拒掉），两处都写了同一字段时整份拒绝。写进 `mission` 的 `summary`、`assignments`、`rationale` 同样挪到 `selected_coa`（实测 refine 补丁这样写，整轮被拒，修复轮把它们置 `null` 才通过，方案说明也丢了）；写成 `null` 的物理平台字段或方案字段留在原处按删键处理，不挪。系统提示要求紧凑输出 JSON：实测缩进排版的 IR 每个 token 约 2.05 个字符，紧凑的约 2.6 个，同样的内容多占约四分之一的输出预算。修订轮推理耗尽后重问时只列前 12 条问题，其余下一轮再列：实测带着 56 条问题的清单催它“先修一部分”，连续两次都耗尽了推理预算。合理性问题里附带修法所需的数值（开火时刻探测不到目标时给出可探测时段，航路超时时给出已飞完的航点数和所需平均速度），模型不必在思考里重算；一轮修不完可以先修一部分，问题总数不增加就会被接受。输出的 `trace` / `attempts` 里用 `patched` 标出哪些轮是补丁。

## 6. COA Markdown 入口

结构化 COA 走五步工具链：COA 解析 → 模板匹配 → 坐标解算（WGS-84）→ AFSIM 生成 → 四层静态验证（语法 / 语义 / 一致性 / 战术）。`afsim_agent_loop` 把预处理和自修正封装在一起；只扩展本工具，不改变通用 Agent 主循环或自然语言 → ScenarioIR 流水线。

| 模式 | 机制 |
|---|---|
| `classic`（默认） | 原固定流水线：错误依赖图 + 反向 PageRank 定位根因，确定性修复；不调用大模型 |
| `react` | Thought → Action → Observation，根据真实工具反馈逐步决策 |
| `self-ask` | 拆解最多 3 个子问题，按依赖顺序回答，再合成动作；拒绝循环或不存在的依赖 |
| `step-back` | 先提炼全局约束再执行动作，连续两周期无改善时重新抽象，保留成果 |
| `verify` | 根据 COA 独立列检查项，再生成、真实静态验证、模型审查和修正；修改后需重新审查 |
| `breadth` | 从同一已验证基线独立执行最多 3 个候选修复序列，每个最多 3 个动作；不是多层树搜索 |
| `auto` | 首轮由模型在 `allowed_strategies` 中选择一次，此后固定 |
| `hybrid` | 每个周期由模型保持或切换策略，共享代码、验证、记忆和预算，不预设切换链 |

五种固定模型策略只能使用所指定策略；其余模型模式需要 `DEEPSEEK_API_KEY`。API 失败会明确返回错误并保留已有产物，不静默降级。密钥通过环境变量传入，不放入工具参数或轨迹。

```python
import asyncio, json
from nanobot.agent.tools.afsim_agent_loop import AFSIMAgentLoopTool

raw = asyncio.run(AFSIMAgentLoopTool().execute(
    coa_file_path="nanobot/skills/afsim-scenario/examples/simplified_sead.md",
    mode="react",        # 固定策略；省略 mode 则使用 classic
    max_rounds=5,
    target_score=85,
))
result = json.loads(raw)
print(result["final_score"], result["score_trajectory"])
open("sead.txt", "w", encoding="utf-8").write(result["scenario_code"])
```

自动选型或动态混合只需更换参数：

```python
common = {"coa_file_path": "nanobot/skills/afsim-scenario/examples/simplified_sead.md"}

# 首轮选定一种策略，此后不切换
raw = asyncio.run(AFSIMAgentLoopTool().execute(
    **common, mode="auto", allowed_strategies=["react", "self-ask", "step-back"],
    max_llm_calls=20,
))

# 模型在运行中自行决定保持或切换
raw = asyncio.run(AFSIMAgentLoopTool().execute(
    **common, mode="hybrid", allowed_strategies=["react", "verify", "breadth"],
    max_rounds=5, max_llm_calls=20, breadth_width=3, max_tokens=4096, timeout_s=120,
))
result = json.loads(raw)
print(result["success"], result["termination_reason"], result["llm_calls"])
print(result["strategy_history"])
```

| 参数 | 约束与默认值 |
|---|---|
| `allowed_strategies` | 仅限制 auto/hybrid；默认五种模型策略，非空，按原顺序去重；不能包含 classic/auto/hybrid |
| `max_rounds` | 正整数，默认 5；classic 表示修复轮数，模型模式表示决策周期数 |
| `max_llm_calls` | 正整数，默认 20；路由、分解、回答、审查、候选决策及格式重试共用一个总预算 |
| `breadth_width` | 1–3，默认 3；每轮最多候选数 |
| `max_tokens` | 正整数，默认 4096；单次模型输出预算 |
| `timeout_s` | 有限正数，默认 120；单次模型调用超时（秒） |
| `target_score` | 0–100 的整数，默认 85；仍必须错误数为零 |

每次模型调用只尝试一次 HTTP 请求；格式错误最多额外重试一次，也占总预算。预算或周期耗尽、模型提前 stop、工具/API 失败均不能当作成功；查看 `termination_reason`、`diagnostics` 和 `best_verified`。

breadth 按动作序列和产物 hash 去重，依次按错误更少、得分更高、改动更少择优；不优于基线就保留基线。候选不能覆盖来源 COA、实体、任务、坐标及执行范围；只有被采用分支的修复记录进入长期记忆。所有模型模式沿用 `~/.nanobot/afsim_memory.json`，每次运行仅持久化一次反思。

模型回复须符合当前阶段的 `response_contract`，不是每个阶段都使用动作格式。`fix.rule_id` 只接受当前验证问题中的真实规则，不接受审查检查项 ID；一个 fix 修一条问题并自动复验，同一规则多条问题可连续修复。来源审查不通过且没有工具可修复的静态问题时，返回 `review_unconfirmed` 并保留证据，不继续空耗调用预算。

生成器保留原呼号到平台标识符的映射；部署坐标只采用来源中唯一关联的参考点，缺失或歧义时警告，不复用任意第一个目标。推断坐标标明置信度。COA 阶段触发、任务行为、效果评估及决策分支尚未实现的部分会明确列出；组件定义和注释不等于行为实现。

成功要求非空当前产物已被真实静态验证、达到目标分数且错误为零。verify 还要求当前版本独立审查通过；代码变更会使旧验证和审查失效，切换策略也不能绕过已经启用的审查要求。`verification_report` 的 `source=model_review` 只是补充意见，不是 AFSIM 仿真结果；未完成会标注 `review_unconfirmed`。输出始终为 `validation_scope=scenario_static_rules`、`runtime_verified=false`，需自行用 `mission.exe` 实跑确认。

保留 classic 的 `converged / rounds / history / score_trajectory`，以及 react 的 `success / total_steps / trajectory / reflections / memory_stats`。各模式统一返回 `requested_mode`、`selected_strategy`、`strategy_history`（周期、策略、理由、是否切换）、`termination_reason`、`llm_calls`、`budget` 和 `verification_report`。

## 7. 工具一览

| 工具名 | 作用 |
|---|---|
| `nl_to_afsim` | 自然语言 → AFSIM 想定项目（端到端） |
| `nl_scenario_plan` | 自然语言 → ScenarioIR |
| `scenario_compile` | AFSIM 想定编译器：ScenarioIR → AFSIM 文本（同一 IR 输出一致，不调用大模型） |
| `afsim_agent_loop` | COA Markdown → AFSIM，classic、五种模型策略、auto 单次选型或 hybrid 动态混合 |
| `coa_parse` | 解析 COA Markdown |
| `coord_resolve` | 地理参照解算为 WGS-84 坐标 |
| `template_match` | 实体与平台模板的多维加权匹配 |
| `afsim_generate` | 由 COA、坐标和模板匹配结果生成 AFSIM 代码 |
| `scenario_validate` | 四层想定验证并评分 |

## 8. 能力边界

编译器只放行白名单内的 AFSIM 能力，需求超出白名单时会在“表达不了的需求”里列出，而不是静默生成一个看似正确的想定。

| 类别 | 已放行 |
|---|---|
| 传感器 | `WSF_GEOMETRIC_SENSOR`（按最大探测距离的几何探测） |
| 运动模型 | `WSF_AIR_MOVER`（已验证）；`WSF_SURFACE_MOVER`、`WSF_GROUND_MOVER`（已放行，未经真机验证） |
| 武器 | `WSF_IMPLICIT_WEAPON`，按 `fire_time_s` 定时开火 |
| 断言事件 | `SENSOR_DETECTION_ATTEMPT`、`SENSOR_TRACK_INITIATED`、`WEAPON_FIRED` |

当前不支持、会被标记为能力缺口的内容：电子战/干扰、ESM 无源侦收、通信/数据链、导弹飞行与制导、雷达方程级建模、空间轨道运动、水声探测、自主决策/行为树、燃油与空中加油。

使用时需要注意：

- **武器是即时结算的。** `WSF_IMPLICIT_WEAPON` 配合 `AUTO_ENGAGEMENT_EFFECT`（100 km 球形毁伤，伤害 ≥ 0.99），开火即判定，没有导弹飞行时间。“A 开火后 B 延迟若干秒还击”这类设计中，B 可能在还击前已被判毁。
- **没有编队字段。** 编队只能通过平台命名、初始站位和 COA 任务分配体现，没有长僚机跟随逻辑。
- **开火只看时间。** 不会根据“是否探测到目标”决定开火，需要自己按初始距离和接近速度推算开火时刻。
- **只做作战仿真。** 交通、经济、社会等非作战领域的需求会在入口被直接拒绝。

## 9. 常见问题

| 现象 | 原因与处理 |
|---|---|
| 报“模型输出达到 max_tokens 上限被截断” | 平台多或使用推理模型时输出预算不够，调大 `--max-tokens`（16 个平台建议 32768） |
| 请求超时 | 推理模型单次响应较慢，调大 `--timeout`（如 600） |
| 推理模型花费高、常报“推理过程耗尽了 max_tokens” | 思维链和正文共用 `max_tokens`，按输出 token 计费。最大的浪费是推理耗尽的调用：实测 12v12 extract 推理 46k–65k token，4 次运行里有 2 次首轮就耗尽 65536 的预算，每次白花一整次调用，整次运行的输出 token 从约 110k 涨到 270k–310k。现在某次调用推理耗尽后，那一次重问自动改用 `reasoning_effort=low`。整次运行都用 low（`--reasoning-effort low`、工具参数 `reasoning_effort` 或环境变量 `DEEPSEEK_REASONING_EFFORT`）实测没有明显省钱：输出 112k，默认强度为 105k–112k。非推理模式（`DEEPSEEK_MODEL=deepseek-chat`，即未设置时的默认值）输出只有 31k、耗时约 2 分钟，但 12v12 修完 4 轮仍剩 15 条问题、3 项外部检查不通过，只适合小想定或草稿 |
| 返回“超出适用范围” | 需求命中非作战领域特征词，改写需求 |
| “未能收敛成合法想定” | 查看打印的各轮错误，通常是缺少兵力构成、地理位置或时间窗，或用到了未放行的能力 |
| 提示“请先设置 DEEPSEEK_API_KEY” | 未导出环境变量 |

## 10. 测试与基准

```bash
# 多策略专项测试：假 LLM 和受控工具，不读密钥，禁止网络
.venv/bin/python -m pytest -q tests/tools/test_afsim_orchestrator.py

# 相关离线回归；HTTP Mock 已修复，无需排除 reasoning_effort 用例
.venv/bin/python -m pytest -q tests/tools/test_afsim_orchestrator.py \
  tests/tools/test_afsim_project_emitter.py tests/tools/test_nl_scenario_planner.py \
  tests/test_trajectory.py

# 端到端 smoke: 收敛性、lint/验证器、重复编译确定性
.venv/bin/python scripts/smoke_nl_to_afsim.py --keep

# 通用性基准: 覆盖空/海/陆/天多域与不同信息完整度, 标记静默退化
.venv/bin/python scripts/bench_nl_generality.py --workers 4 --out bench_result.json
```

Windows 下将命令中的 `.venv/bin/python` 换为 `.venv\Scripts\python.exe`。后两条 smoke/基准命令会调用真实 API，不属于默认离线测试。依赖真实 AFSIM 语料的用例在语料目录不存在时自动跳过；Windows 未授予 symlink 创建权限（WinError 1314）时，仅真实 symlink 用例跳过，无需权限的路径解析越界测试仍执行。轨迹 flush 使用可写句柄；同一采集实例的事件时间戳相同时，以 sequence 确认先后，避免漏掉修复依赖，不降低来源或证据校验。

### 多策略真实 API 小样本实测：修复前（2026-11-25）

使用 `deepseek-flash`、`simplified_sead.md`，每例限制 `max_rounds=4`、`max_llm_calls=8`、`max_tokens=4096`、`timeout_s=90`、`breadth_width=3`、`target_score=85`。隔离长期记忆，使用真实生成器、静态验证器和确定性修复库；只对受控故障例的生成结果追加两个多余结束标记，不修改 COA。两组共 40 次真实 HTTP 调用，不包含 `mission.exe` 仿真。

| 正常样例模式 | 模型调用 | 耗时（秒） | 实际结果 |
|---|---:|---:|---|
| classic | 0 | 0.34 | 成功，静态 100 分 / 0 错误 |
| react | 2 | 5.56 | 成功，静态 100 分 / 0 错误 |
| self-ask | 5 | 51.31 | 成功，静态 100 分 / 0 错误 |
| step-back | 4 | 18.25 | 成功；原则数量超限后格式重试一次 |
| verify | 6 | 88.98 | `format_error`；清单超限、审查输出截断及修复动作违规，审查未确认 |
| breadth | 0 | 0.31 | 基线已满足静态目标，直接成功；未实际搜索候选 |
| auto | 3 | 8.45 | 首轮选择 react，此后固定；静态成功 |
| hybrid | 8 | 70.59 | react → verify → react；修复字段违规后 `budget_exhausted`，审查未确认 |

正常样例 6/8 成功，所有成功产物均另行静态复验为 100 分、0 错误。verify/hybrid 即使静态满分，也没有绕过未通过的来源一致性审查；模型提到坐标、阶段与任务实现等疑点，审查意见仍需人工核实，不能当成仿真结论。

受控故障基线为 80 分、2 条真实 `SYN_001` 错误：breadth 两次输出含禁止动作的候选，2 次调用后 `format_error`，没有候选被执行；verify 两次未返回顶层检查清单，生成前即 `format_error`；hybrid 在 8 次调用中由 react 切换到 breadth，实际修复一条错误、提高到 90 分 / 1 错误，但候选格式违规后预算耗尽。该组 0/3 成功。

以上为修复前的单样本、有限预算结果，不是策略成功率基准；保留作为对照，不代表修复后的运行结果。

### 本地修复与真实 API 复测（2026-11-25）

修复后，AFSIM/NL、轨迹、工具加载/注册及上下文相关离线回归合计 **616 passed / 14 skipped**；修改文件 Ruff 与 `git diff --check` 通过。跳过项涉及缺失的真实语料、无权限创建真实 symlink，以及未安装兄弟仓库时的跨仓契约比对。新增回归覆盖阶段协议、重复规则修复、候选择优、坐标/呼号一致性、生成确定性、Windows flush 与相同时间戳下的依赖/恢复。

真实复测沿用上述每例预算，原正常/故障样例不修改 COA，另加一个独立的合成静态布设样例验证 verify 正向路径。共 **32 次 HTTP 调用**，长期记忆隔离，未运行 `mission.exe`。

| 正常样例模式 | 模型调用 | 耗时（秒） | 实际结果 |
|---|---:|---:|---|
| classic | 0 | 0.30 | 静态成功，100 分 / 0 错误 |
| react | 2 | 5.89 | 静态成功，100 分 / 0 错误 |
| self-ask | 5 | 20.98 | 静态成功，100 分 / 0 错误 |
| step-back | 2 | 7.39 | 静态成功，本次无格式重试 |
| verify | 2 | 13.39 | `review_unconfirmed`；如实指出阶段/任务/效果/决策能力缺口 |
| breadth | 0 | 0.44 | 基线静态成功，未搜索候选 |
| auto | 4 | 15.56 | 首轮选择 step-back，此后固定，静态成功 |
| hybrid | 2 | 5.61 | 选择 react，静态成功；本例无需切换 |

正常组 7/8 静态成功，共 17 次调用。完整 SEAD 的 verify 未确认是需求能力缺口，不是格式错误；不以静态满分替代完整性审查。

| 受控故障模式 | 模型调用 | 耗时（秒） | 实际结果 |
|---|---:|---:|---|
| breadth | 1 | 3.73 | 两个独立候选分别得到 100/0 与 90/1；采用前者，修掉两条 `SYN_001` |
| verify | 4 | 32.83 | 两条静态错误已修复，100/0；完整来源能力审查仍未通过，`review_unconfirmed` |
| hybrid | 8 | 60.84 | step-back → verify，静态错误清零；最后修改后未完成重新审查，`budget_exhausted` |

故障组 1/3 最终成功，共 13 次调用；静态错误均清零，但来源审查不能绕过。独立合成样例仅要求一个红方静态雷达实体及绝对坐标，不要求阶段任务、搜索或交战；verify 用 2 次调用、13.97 秒完成审查，静态复验 100/0。它不是原 SEAD 的缩减替代结果。

所有最终产物另行静态复验均为 100 分、0 错误；所有结果仍是 `runtime_verified=false`。本次无格式错误或截断，但小样本不保证其他输入的模型协议遵循，也不保证 hybrid 在小预算内完成全部审查。
