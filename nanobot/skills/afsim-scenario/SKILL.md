---
name: afsim-scenario
description: 将自然语言需求或结构化 COA 转为 AFSIM 想定；支持默认 ScenarioIR 确定性编译、模型直接写 AFSIM、模型生成 ScenarioIR 后写 AFSIM，以及代码级 ReAct 静态校验与授权实跑修复。用于想定生成、COA 转 AFSIM、模型写代码、雷达武器场景、mission 验证和回放产物准备；Mystic 回放与 Warlock 交互观察另读 afsim-review。
metadata:
  nanobot:
    requires:
      bins: []
      env: []
    always: false
---

# AFSIM Scenario Generator — 作战规划 → AFSIM 想定

把输入需求转为版本化想定。依据用户选择生成模式；区分静态通过、实跑通过和界面回放通过。保留原始需求及上游 COA，不回调任务规划器削弱条件。

## 选哪条入口

| 输入 / 目标 | 入口 | 说明 |
| --- | --- | --- |
| 自然语言，保留原默认链路 | `nl_to_afsim`, `generation_mode="ir_compile"` | 模型生成 ScenarioIR，确定性编译生成 AFSIM |
| 自然语言，模型直接写代码 | `nl_to_afsim`, `generation_mode="llm_direct"` | 不经过 IR，不调用编译器；`codegen_strategy` 默认 `react` |
| 自然语言，先结构化再由模型写代码 | `nl_to_afsim`, `generation_mode="llm_from_ir"` | 校验并冻结模型 IR，再模型写 AFSIM；不调用编译器 |
| 界面已选择生成模式的任务 / 固定 COA 交接 | `nl_to_afsim` | 读取冻结原文，按界面模式执行入口 A；工具强制应用当前配置 |
| 未选择新生成模式的既有结构化 COA 工具链 | `afsim_agent_loop` | 按下文入口 B，保持既有来源和执行范围 |
| Mystic 回放 / Warlock 交互运行 | `afsim-review` Skill | 按需加载手册与环境发现脚本，不把 GUI 启动当作验证成功 |

自由文本不要直接传给 `coa_parse`，该工具依赖结构化表格。运行上下文存在想定生成选项时，必须使用 `nl_to_afsim`：先读取本会话任务或冻结 COA，以完整原文及只读验收条件传入 `request`，把 `output_path` 设为本会话产物目录。不得改用旧模板工具或自行写最终源码来代替所选模式；不得偷偷改写来源或省略未实现行为。仅未选择新模式的旧 COA 调用保持入口 B。

## 入口 A：自然语言 → 想定产物

### 默认确定性编译

保留 `ir_compile`：模型提取和修复 ScenarioIR，Schema / 能力约束校验，再由编译器生成 AFSIM。该模式修复 IR，不靠猜测式文本补丁提高评分。

`nl_scenario_plan` 只生成 IR；`scenario_compile` 只编译 IR。下文 IR 校验和 capability 字段适用于这些默认组件，不要当作两种模型代码模式也执行了全部相同检查。

### 模型代码生成与 ReAct

用户要求模型写代码时，明确设置 `llm_direct` 或 `llm_from_ir`。从需求确定平台、时长、组件、输出和验收事件，不写死测试场景参数。默认 ReAct 将随包安装的 `references/code-authoring.md` 传给模型，结果 `skill_context` 记录参考标识和内容哈希。非作战策略使用独立的编写规则，结果 `authoring_profile` 标识运行范围。

默认 `react` 由模型选择 `write_code`、`patch_code`、`validate_static`、`run_runtime` 和 `finish`。在 `llm_direct` 中设置 `codegen_profile="single_file_noncombat"` 时，ReAct 使用非作战编写规则，且只有通过对应的源码校验才允许实跑。非作战单文件模式还可选 `self-ask`（分解、逐问作答、综合写代码）、`step-back`（抽象原则后写代码）、`verify`（先列清单，校验后审查当前哈希）或 `breadth`（独立生成两份，由宿主比较真实验证结果）。这四种在每次写入后由宿主执行校验和已授权的运行；`llm_from_ir` 仍保持 ReAct。

补丁必须由模型提出、唯一匹配；每次修改使旧验证失效。保留逐版源文件、模型响应、诊断和源码哈希，不手改最终文件后沿用旧验收。

- `runtime_validate=false`（默认）：仅静态验证，不能声称 mission 已成功运行。
- `runtime_validate=true`：明确授权实跑；宿主必须提供运行时发现或用户指定的 `AFSIM_MISSION_EXE`。由现有 ExecTool 工作区 / sandbox guard 检查，不绕过权限。
- `max_codegen_steps` 默认 12，上限 32；`runtime_timeout_s` 默认 30，上限 600；`max_tokens` 为单次输出预算。预算耗尽或模型截断不等于成功。
- `acceptance_json` 可声明 `expected_platforms`、`minimum_observers`、`event_assertions`。每条事件支持 `event_type`、`source_platform`、`target_platform`、`minimum_count`；沿需求建立，不为过关删减。
- 当前执行 profile 是单文件：不允许 include、外部资源、宿主 I/O、网络、DIS/XIO、系统命令。不得用 Warlock / Skill 绕过限制。

核对返回的 `success`、`runtime_verified`、`termination_reason`、`static`、`runtime`、`source_unchanged`、`input_unchanged`，以及 `artifact_hash` / `validated_artifact_hash` / `runtime_artifact_hash` 是否对应当前源。静态得分不是完整语义保证；运行警告需报告，不能只报退出码。

### 运行与回放产物

先按 `afsim-review` 定位目标版本的程序与手册，不写死安装目录。Mystic 需要模型源中声明 `event_pipe` 并由本次运行产生新 `.aer`；事件断言使用 `.evt`，二者不能混同。GUI 需用户要求或批准，没有桌面交互工具时只交付启动命令及人工核对点，并标注界面尚未验证。

两个模型模式不使用确定性编译模板；默认模式和 COA 工具链照常保留各自模板与检查机制。

API key 走 `DEEPSEEK_API_KEY` 环境变量，别写进工具参数（会进 trace 和反思记忆）。
`DEEPSEEK_BASE_URL` / `DEEPSEEK_MODEL` 可切换到任意 OpenAI 兼容服务。

### 输出里必须看的七处

| 字段 | 含义 |
| --- | --- |
| `validator.score` | 四层验证器评分，语法/语义/一致性/战术 |
| `capability_gaps` | **需求里表达不了的能力**，代码扫需求文本得出，不依赖模型自述 |
| `unverified_capabilities` | 用到了放行但未经 `mission.exe` 实跑验证的 AFSIM 类型 |
| `normalizations` | 代码对 IR 做的确定性修正（如删掉无航路的 mover） |
| `requirements_audit` | 需求核对轮结果：`met` 为模型对照代码推算的事实表确认需求数值都已满足，`unconfirmed` 为核对过但最终版没得到确认，空串为未进行 |
| `requirement_checks` / `requirement_notes` | 从需求原文抽出、由代码逐版核验的数值条款；notes 记录被丢弃的条款和抽取失败原因，空列表表示没抽到或未开启 |
| `trace` | 每轮 extract / repair / refine / audit 修了什么 |

`capability_gaps` 非空不代表失败，代表**部分建模 + 缺口已声明**。这是刻意的：
表达不了就如实说，绝不用相近字段假装实现。实测中模型会把几何传感器改名叫
`ESM_SENSOR` 就当侦收做完了，还在 assumptions 里写"使用默认干扰频段"——
而想定里根本没有干扰。这类静默退化比直接报错危险得多。

### 默认 IR 校验与能力范围

按需读取 `references/ir-validation.md`：域与 mover 约束、保守几何可达性、机动性一致性及能力边界。不要让局部文本分类或静态评分替代完整行为验收。

基础 RF 标量雷达和有库存隐式武器已有支持与运行测试；高级雷达、导弹飞行/制导及其他领域需求仍须按当前 registry 与实际证据报告，不沿用旧缺口描述否定已实现能力，也不隐瞒未支持部分。

## 语法权威性顺序（重要）

判断 AFSIM 语法时按这个顺序，不要反过来：

1. **官方 demo 语料**（下文以 `$AFSIM_DEMOS` 表示其 `examples/demos` 目录）
   （4749 文件、40+ 领域）—— 已知能跑的代码
2. AFSIM 官方文档
3. 本目录 `afsim-refs/` 下的二手总结

`afsim-refs/corpus-facts.md` 是从官方语料实测出来的事实表（坐标四种格式、side 任意
标识符、脚本体是另一门语言、块起始的歧义形态…），**并且记录了 `quick-ref.md` 与
`errors-ref.md` 已被证伪的两处说法**：行尾注释其实合法、十进制度坐标其实合法。
引用那两份文档前先看勘误。

## 检查器与语料回归

`scripts/validate_afsim.py` 既能查单文件，也能对整份语料量化误报：

```bash
# 查单个想定
python3 scripts/validate_afsim.py scenario.txt

# 官方 demo 语料回归（4749 文件，约 45 秒；0-error 率 <99% 则退出码非 0）
export AFSIM_DEMOS=/path/to/afsim_verify/examples/demos
python3 scripts/validate_afsim.py --corpus "$AFSIM_DEMOS"

# 定位某条规则的误报根因
python3 scripts/validate_afsim.py --corpus DIR --explain SYN_002
```

当前基线：官方 demo **4728/4749 = 99.6% 零 error**；air_to_air 语料 113/113 零 error。
改任何检查规则后都要重跑这两个数字——检查器的价值取决于它在已知能跑的代码上有多干净，
误报会让自修正循环去改本来正确的代码。

剩余 89 个 error 里 48 个来自 `satellite_demos/.../satcat.txt`（NORAD 目录转储，
平台名真的重复），其余是"块在本文件打开、在另一个文件闭合"这类单文件验证器固有的局限。

## 入口 B：结构化 COA Markdown → 想定（五步工具链）

### WebUI 规划交接与多轮续修

当会话首轮指定 `scenarios/<handoff_id>/coa.md` 时，这是服务固定的结构化 COA 快照，使用本入口的 COA 解析／模板／坐标／生成工具链，不将其改走自然语言入口。先读取该工作区相对路径，核对执行范围、实体清单、地理参考和阶段条件；只执行快照中的已选行动。背景实体不额外执行未选任务；缺少参数或文本涉及未选依赖时，在当前聊天询问用户，不自动补前置行动。

首次生成的想定、解析结果和当前结构数据均保存到同一 `scenarios/<handoff_id>/` 目录，工具的 `output_path`／`output_dir` 显式指向该目录。不要覆盖来源 `coa.md` 或 `source.json`，不要写到其他会话场景目录。模型、工具与修复机制沿用本技能现有配置。

后续用户提出修改时，先读取该会话目录中的当前产物与结构数据，在这些当前数据上修改并更新同目录产物；保留首轮失败、工具错误和用户反馈历史。固定来源是本会话的快照，不读取 `.nanobot/plans/` 最新稿替换来源，不自动另开会话。规划新版本需要用户显式再次交接，产生新来源和新会话。

交接派发中断或生成失败时先查看已有会话／文件并澄清，不自动重复首轮。规划结构报告不等于真实想定 lint 或仿真结果，未执行的验证不得声明通过。

### 编排模式与预算

`afsim_agent_loop` 支持以下模式，只作用于结构化 COA 入口，不改变自然语言 → ScenarioIR 或通用 Agent 主循环：

| mode | 行为 |
| --- | --- |
| `classic`（默认） | 原固定生成／静态验证／确定性修复流程，不调用模型 |
| `react` | Thought → Action → Observation，依据真实反馈逐步选择工具 |
| `self-ask` | 最多 3 个子问题，按依赖顺序回答后合成动作，拒绝循环或缺失依赖 |
| `step-back` | 先抽象全局约束再行动，连续两周期无改善时重新抽象，不重置成果 |
| `verify` | 根据 COA 独立列清单，再生成、实际验证、模型审查并修正；修改后重新审查 |
| `breadth` | 每轮最多 3 个独立候选修复序列、每个最多 3 个动作，从同一已验证基线择优，不做树搜索 |
| `auto` | 首轮自动选择一种允许策略，此后固定 |
| `hybrid` | 每周期自动保持或切换策略，共享当前代码、验证、记忆及总预算 |

固定策略只能使用指定的策略。auto/hybrid 使用 `allowed_strategies` 限制选择：默认五种模型策略，必须非空，按顺序去重，不含 classic/auto/hybrid。不预设混合模式的固定切换链，查看返回的 `strategy_history` 获取周期、策略、依据及是否切换。

调用示例（密钥仅从 `DEEPSEEK_API_KEY` 环境变量读取）：

```text
afsim_agent_loop(coa_file_path="scenarios/<handoff_id>/coa.md", mode="self-ask")
afsim_agent_loop(coa_file_path="scenarios/<handoff_id>/coa.md", mode="auto",
  allowed_strategies=["react", "self-ask", "step-back"], max_llm_calls=20)
afsim_agent_loop(coa_file_path="scenarios/<handoff_id>/coa.md", mode="hybrid",
  allowed_strategies=["react", "verify", "breadth"], max_rounds=5,
  max_llm_calls=20, breadth_width=3, max_tokens=4096, timeout_s=120)
```

`max_rounds=5` 在 classic 中为修复轮数，在模型模式中为决策周期数；`max_llm_calls=20` 是所有模型调用的共享总上限，路由、分解、回答、审查、候选和格式重试均计入。`breadth_width=3` 限定 1–3；`max_tokens=4096`、`timeout_s=120` 分别为每次调用的输出预算和超时。参数均须为正数（计数为整数）；`target_score=85` 为 0–100 整数，仍须错误数为零。格式错误最多额外重试一次并占预算；API 失败不静默回退。

候选只能修复真实验证问题或做只读查询，不能覆盖来源 COA、实体、任务、坐标、仿真时长和已选执行范围。按动作及产物 hash 去重，优先错误更少、得分更高、改动更少，不优于基线则保留基线；只有采用分支的修复记忆会合并，未选分支不写长期记忆。生成使用工具预处理得到的完整来源，不能用模型自行编造的参数替代。

模型回复须遵循当前阶段的 `response_contract`：清单、原则、子问题与动作不是同一种格式。fix 只引用当前真实验证问题的 rule_id，不引用清单检查项 ID；每次修一条并自动复验，同一规则的多条问题可连续修。来源审查失败且没有可修复静态问题时，返回 `review_unconfirmed` 并保留证据，不重复消耗预算。

部署坐标仅采用来源中唯一关联的参考点；缺失或歧义时警告，不任取第一个目标。呼号到平台标识符的归一化保留映射，推断坐标注明置信度。阶段触发、任务行为、效果评估和决策分支的未实现部分必须如实报告；组件定义或注释不能算作行为已实现。

成功必须当前非空代码已真实验证、达到目标分数且错误为零；代码改变立即使旧验证和审查失效。verify 还需当前版本审查通过，切换策略不能绕过已启用的审查要求。`verification_report.source=model_review` 是补充意见，不是仿真证据；审查未完成会标注 `review_unconfirmed`。输出始终为 `validation_scope=scenario_static_rules`、`runtime_verified=false`，不能据此声称已经通过 `mission.exe` 真机验证。

预算／周期耗尽、提前 stop 或工具失败时，核对 `success`、`termination_reason`、`diagnostics`、`best_verified`，不要把失败自动改成成功或重启任务。classic 保留 `converged / rounds / history / score_trajectory`，模型模式保留 `trajectory / total_steps / reflections / memory_stats`；新增统一的 `requested_mode / selected_strategy / strategy_history / llm_calls / budget / verification_report`。长期记忆沿用 `~/.nanobot/afsim_memory.json`，每次运行仅持久化一次反思。

## 核心算法流程

```
输入: COA MD 文件（由 MissionOrch-LC 生成）
  │
  ▼
Step 1: 结构化解析（coa_parse 工具）
  │   提取: entities[], phases[], geo_refs[], matrix[][], effects[], decision_points[]
  │
  ▼
Step 2: 语义映射 + 模板匹配（template_match 工具）
  │   对每个 entity: platform_code → 查 platform-mapping.yaml → AFSIM 参数集
  │   对每种 category: 选择最优模板组合 (platform + sensor + weapon + mover)
  │   特征匹配算法: 按 (category, side, weapons, sensors) 加权余弦相似度排序
  │   去重分组: 相同 platform_code 共享 platform_type 定义
  │
  ▼
Step 3: 坐标解算（coord_resolve 工具）
  │   geo_ref hint（"距目标岛礁 480km"）→ 基于参考点 + 方位 + 距离 → d:m:s 坐标
  │   解算算法: WGS-84 大圆距离 (Haversine/Vincenty), 多约束加权交叉定位
  │
  ▼
Step 4: 分模块代码生成（afsim_generate 工具）
  │   4a: radar_signature / optical_signature 定义
  │   4b: weapon_type 定义（从武器清单映射）
  │   4c: platform_type 定义（按 category 分组，去重）
  │   4d: platform 实例 + route 状态机（COA action 序列 → 航路点）
  │   4e: 全局配置（random_seed, end_time, log_file）
  │   4f: 冲突检测（频谱/空间/资源冲突）
  │
  ▼
Step 5: 自检验证（scenario_validate 工具）
  │   Level 1: 语法 (块闭合/关键字/坐标格式/单位)
  │   Level 2: 语义 (引用一致性/类型匹配/side统一)
  │   Level 3: 一致性 (platform_type↔platform/weapon引用/名称去重)
  │   Level 4: 战术合理性 (速度高度/传感器覆盖/武器射程)
  │   评分: 0-100 分, 按严重度扣分
  │
  ▼
Step 6: 输出到 staging + 归档闭环
```

## Step 1: 结构化解析

使用 `coa_parse` 工具读取 COA MD 文件:

```
coa_parse(file_path="/path/to/coa_output.md")
```

返回结构化 dict:

```json
{
  "name": "方案名称",
  "description": "方案概述",
  "entities": [
    {"unit_id": "B_AWACS", "platform_code": "KJ-500", "quantity": 1, "side": "BLUE", "role": "预警指挥", "weapons": "无", "base": "<BASE:B-Mainland>"}
  ],
  "phases": [
    {"phase_id": "Phase_1", "name": "起飞与编队集结", "trigger": "ON_START"}
  ],
  "geo_refs": [
    {"ref_id": "<BASE:B-Mainland>", "type": "BASE", "side": "BLUE", "hint": "距目标岛礁800km"}
  ],
  "matrix": [
    {"unit_id": "B_AWACS", "phase_id": "Phase_1", "actions": ["TAKEOFF <BASE:B-Mainland>", "MOVE_TO <ORBIT:ORB-AWACS>"]}
  ],
  "effects": [...],
  "decision_points": [...]
}
```

如果 `coa_parse` 工具不可用，Agent 应直接用 `read_file` 读取 MD 文件并手动解析表格。

## Step 2: 语义映射 + 模板匹配

### 2.1 使用 template_match 工具

```
template_match(
  entities_json="<coa_parse返回的entities JSON>",
  mapping_path="/path/to/platform-mapping.yaml"  // 可选，默认自动定位
)
```

返回:
- `matches[]`: 每个 entity 的匹配结果 (matched_mapping, similarity_score, components)
- `platform_groups[]`: 去重后的平台组 (afsim_type_name, category, mover, total_quantity)
- `summary`: 统计 (unique_platform_types, avg_similarity)

### 2.2 平台映射

加载 `platform-mapping.yaml`（与本文件同目录），按 platform_code 查找 AFSIM 参数:

```yaml
# 示例: platform_code = "KJ-500"
KJ-500:
  icon: E-3_AWACS          # AFSIM icon 名
  mover: WSF_AIR_MOVER     # 基类型
  category: awacs          # 功能分类（决定传感器/武器组合）
  speed: 450 kts
  altitude: 35000 ft msl
```

### 2.3 模板选择算法（由 template_match 工具自动执行）

对每个 entity，按以下优先级选择模板:

1. **精确匹配**: platform_code 完全命中 → score=1.0
2. **加权余弦相似度**: 多维特征向量 (category 0.35 + side 0.15 + weapons 0.25 + sensors 0.15 + role 0.10)
3. **回退匹配**: 使用 GENERIC_AIR/GENERIC_GROUND

### 2.4 参考模板位置

| 模板类型 | 路径 |
|----------|------|
| 快速参考 | `afsim-refs/quick-ref.md` |
| 平台模板 | `afsim-templates/platform/` |
| 传感器模板 | `afsim-templates/sensor/` |
| 武器模板 | `afsim-templates/weapon/` |
| 处理器模板 | `afsim-templates/processor/` |
| 脚本模板 | `afsim-templates/script/` |
| 完整语法 | `afsim-refs/complete-ref.md` |
| Demo 索引 | `afsim-refs/demos-index.md` |
| 报错索引 | `afsim-refs/errors-ref.md` |
| COA 映射指南 | `references/coa-to-afsim-guide.md` |

## Step 3: 坐标解算

使用 `coord_resolve` 工具:

```
coord_resolve(
  geo_refs_json="<coa_parse返回的geo_refs JSON>",
  center_lat=27.5,        // 目标区域中心纬度
  center_lon=122.5,       // 目标区域中心经度
  default_side="blue"
)
```

COA 中的地理参考多为**相对描述**（如 "距目标岛礁 480-520km"），该工具自动:

1. **解析绝对坐标**: 如 hint 中包含 d:m:s 或 decimal degrees → 直接解析
2. **提取距离约束**: 正则匹配 "距XXX NNNkm" / ">NNNkm" 等模式
3. **推断方位角**: 从关键词（"西侧"→270°, "前方"→90°）或 ref_type 推断
4. **大圆正算**: Haversine/Vincenty 公式计算目标坐标
5. **多约束加权求解**: 多个距离约束时按精度加权平均

**坐标格式要求**: AFSIM 使用 `d:m:s N/S E/W` 格式，如 `30:00:00n 120:00:00e`。

详细算法见 `references/coa-to-afsim-guide.md`。

## Step 4: 分模块代码生成

使用 `afsim_generate` 工具自动完成代码合成:

```
afsim_generate(
  coa_data_json="<coa_parse返回的完整JSON>",
  coords_json="<coord_resolve返回的JSON>",
  matches_json="<template_match返回的JSON>",
  scenario_name="my_scenario",
  end_time_sec=21600          // 6小时
)
```

返回:
- `scenario_code`: 完整 AFSIM 想定代码 (可直接保存为 .txt)
- `stats`: 统计 (platform_types, platform_instances, sensors, weapons, route_waypoints)
- `conflicts`: 冲突检测结果 (频谱/空间/资源)
- `warnings`: 生成过程中的警告

工具自动生成以下模块（也可由 Agent 手动逐模块生成）:

### 4a: Signature 定义

```text
radar_signature {{NAME}}_SIGNATURE WSF_RADAR_SIGNATURE
   constant {{RCS}} m^2
end_radar_signature
```

### 4b: platform_type 定义

从 Step 2 的映射结果生成。每个唯一的 platform_code 生成一个 platform_type。

### 4c: sensor 定义

按 entity 的 category 分配传感器:
- awacs → 远程预警雷达 sensor
- ew → ESM 命名的组件定义；不代表已实现被动侦收或电子战任务行为
- fighter → 火控雷达 sensor
- sam → 搜索雷达 + 火控雷达

### 4d: weapon_type 定义

从 entity 的 weapons 字段解析武器列表，查武器映射表生成。

### 4e: platform 实例 + route

这是最核心的算法。从 COA matrix 中每个 entity 在每个 phase 的行动序列推导 route:

| COA 行动关键词 | AFSIM route 转换 |
|----------------|------------------|
| TAKEOFF <BASE:X> | 初始 position = BASE 坐标 + speed |
| MOVE_TO <WAYPOINT:X> | route position = WAYPOINT 坐标 + speed |
| PATROL <ORBIT:X> | 两个相邻 position 形成巡逻轨道 |
| ENGAGE | 不生成 route 点，当前未实现发射行为，必须列为能力缺口 |
| LOITER | 同一 position 停留（end_time 控制） |
| EGRESS / RTB | route position 指向撤离点/基地 |
| REFUEL | route position = 加油区坐标 |

### 4f: processor / comm

按映射生成组件定义；这不等于数据链、SHARE_TRACK 或任务协同已经实现，未实现的行为必须保留在警告中。

### 4g: 全局配置

```text
random_seed 1
end_time {{仿真总时长}} sec
log_file output/{{scenario_name}}.log
thread_count 4
```

## Step 5: 自检验证

使用 `scenario_validate` 工具进行多层级校验:

```
scenario_validate(
  scenario_code="<生成的AFSIM代码>",
  coordinator_json="<coa_parse返回的JSON>"  // 可选, 用于交叉验证
)
```

返回:
- `score`: 0-100 评分 (errors -10, warnings -3, info -1)
- `grade`: A/B/C/D/F 等级
- `issues[]`: 每个问题的详细描述 + 修复建议 + 行号
- `pass`: 是否通过 (errors == 0)

### 四级验证清单

- [ ] 所有 `end_*` 闭合完整（platform_type/end_platform_type, mover/end_mover 等）
- [ ] 基类型拼写正确（`WSF_PLATFORM`, `WSF_AIR_MOVER`, `WSF_GEOMETRIC_SENSOR` 等）
- [ ] 坐标格式 `d:m:s N/S E/W`（如 `30:00:00n 120:00:00e`）
- [ ] 高度单位 `ft msl` 或 `m agl`
- [ ] 速度单位 `kts` 或 `m/s`
- [ ] 时间单位 `sec` 或 `min`
- [ ] weapon/sensor 名称引用一致
- [ ] 无行尾注释（AFSIM 不支持 `#` 注释在行尾）
- [ ] side 字段统一为 `red` / `blue`

## Step 6: 输出与归档

### 输出

按用户指定的工作区输出目录保存产物；未指定时使用工具默认路径。模型代码模式沿用工具的独立 run / version 目录，不移动文件冒充原版本验收。

告知用户:
- 输出路径及当前源码哈希
- platform_type、sensor / weapon 列表及实际库存
- 静态 / mission / GUI 验证分别完成到哪一步；运行警告和未实现范围
- 需要回放或交互观察时按 `afsim-review` 操作，打开界面本身不算验证通过

### 归档闭环

仅在用户明确要求归档或移动时执行；保留输入、失败版本和证据，不因 GUI 打开或模型自述自动标记 verified。

## 渐进披露

| 层级 | 文件 | 何时加载 |
|------|------|----------|
| 0 | name / description | SkillsLoader 摘要；正文按需读取 |
| 1 | `references/code-authoring.md` | 模型写 AFSIM；代码作者也从包内加载 |
| 1 | `references/ir-validation.md` | 默认 IR 校验细节 |
| 1 | `afsim-review` Skill | 环境发现、Mystic / Warlock 手册与操作边界 |
| 1 | `platform-mapping.yaml` | 执行 Step 2 时 |
| 2 | `references/coa-to-afsim-guide.md` | 需要坐标解算或详细映射示例时 |
| 3 | `afsim-refs/quick-ref.md` | 需要 AFSIM 语法参考时 |
| 4 | `afsim-refs/errors-ref.md` | 遇到报错时 |
| 5 | `afsim-refs/complete-ref.md` | 需要完整语法时 |
| 6 | `afsim-refs/demos-index.md` | 需要 Demo 参考时 |

## 算法工具链

| 工具名 | 功能 | 算法核心 |
|--------|------|----------|
| `afsim_agent_loop` | COA → AFSIM 全流程自修正 | classic／五种模型策略／auto／hybrid，共享验证和预算 |
| `coa_parse` | COA MD → 结构化 JSON | Markdown 表格解析 + 正则实体抽取 |
| `template_match` | 实体 → AFSIM 模板 | 多维加权余弦相似度 + 约束满足 |
| `coord_resolve` | 地理描述 → d:m:s 坐标 | WGS-84 Haversine/Vincenty + 多约束求解 |
| `afsim_generate` | 结构化数据 → AFSIM 代码 | Action→Route 状态机 + 冲突检测图 |
| `scenario_validate` | AFSIM 代码 → 评分 | 四层校验 (语法/语义/一致性/战术) |

## 示例文件

| 文件 | 说明 |
|------|------|
| `examples/simplified_sead.md` | 简化 SEAD 测试 (6 实体, 3 阶段) |
| `examples/full_sead_coa.md` | 完整 SEAD 方案 (6 编队, 7 阶段, 来自 MissionOrch-LC) |

## 命令入口

| 触发 | 功能 |
|------|------|
| 用户提供 COA MD 文件路径 | 全自动 COA → AFSIM 转化（5 步工具链） |
| "生成 AFSIM 想定" + COA 描述 | 半自动，逐模块确认 |
| "修改想定" + 修改需求 | 基于已有想定增量修改 |
| "验证想定" + AFSIM 代码 | 仅执行 Step 5 验证 |
