"""AFSIM 想定编译器（AFSIM Scenario Compiler）— ScenarioIR → AFSIM 2.9 文本。

本包的确定性编译组件负责 ScenarioIR 到 AFSIM 语法的可复现映射:

  ScenarioIR JSON
    → Pydantic 强类型校验 (schemas)
    → 能力白名单检查 (capabilities)
    → Jinja2 模板确定性渲染 (compiler)
    → AFSIM 文本
    → 静态检查 (linter)

关键性质: 同一个 ScenarioIR 输入必然得到同一份 AFSIM 输出, 编译过程不调用大模型。
这样 LLM 的不确定性被限制在"自然语言 → ScenarioIR"这一步, 只要 IR 通过校验,
落到 AFSIM 文本的映射就是可复现、可审计的。

上游 (LLM 负责): 自然语言 → MissionSpec / COA / ScenarioIR
编译器 (确定性): ScenarioIR → AFSIM 文本
可选 code_react: 自然语言/只读 ScenarioIR → LLM 写 AFSIM → 校验与模型修复;
               显式授权后可使用 AFSIM 实跑反馈，不调用上述确定性编译器。
"""

from __future__ import annotations

from nanobot.afsim.capabilities import (
    DEFAULT_CAPABILITY_REGISTRY,
    Capability,
    CapabilityKind,
    CapabilityRegistry,
    Evidence,
)
from nanobot.afsim.compiler import AfsimCompiler, CompileError, compile_scenario
from nanobot.afsim.geometry import (
    GeometryFinding,
    check_geometry,
    ground_distance_m,
    min_separation_m,
    position_at,
    route_duration_s,
    route_length_m,
    slant_range_m,
    waypoint_times_s,
)
from nanobot.afsim.linter import (
    LintDiagnostic,
    LintResult,
    Severity,
    expand_project,
    lint_afsim,
    lint_project,
)
from nanobot.afsim.project_emitter import emit_project, write_project
from nanobot.afsim.provenance import SourceKind, TrustLevel, ValidationStatus
from nanobot.afsim.schemas import (
    COA,
    Diagnostic,
    Domain,
    EventAssertion,
    GeoPoint,
    MissionSpec,
    PlatformIntent,
    PlatformIR,
    PlatformSensorIR,
    PlatformWeaponIR,
    RoutePointIR,
    RunStatus,
    ScenarioIR,
    ScheduledEngagementIR,
    SensorIR,
    Side,
    SimulationResult,
    TaskAssignment,
)

__all__ = [
    "COA",
    "AfsimCompiler",
    "Capability",
    "CapabilityKind",
    "CapabilityRegistry",
    "CompileError",
    "DEFAULT_CAPABILITY_REGISTRY",
    "Diagnostic",
    "Domain",
    "EventAssertion",
    "Evidence",
    "GeoPoint",
    "GeometryFinding",
    "LintDiagnostic",
    "LintResult",
    "MissionSpec",
    "PlatformIR",
    "PlatformIntent",
    "PlatformSensorIR",
    "PlatformWeaponIR",
    "RoutePointIR",
    "RunStatus",
    "ScenarioIR",
    "ScheduledEngagementIR",
    "SensorIR",
    "Severity",
    "Side",
    "SimulationResult",
    "SourceKind",
    "TaskAssignment",
    "TrustLevel",
    "ValidationStatus",
    "check_geometry",
    "compile_scenario",
    "emit_project",
    "expand_project",
    "ground_distance_m",
    "lint_afsim",
    "lint_project",
    "min_separation_m",
    "position_at",
    "route_duration_s",
    "route_length_m",
    "slant_range_m",
    "waypoint_times_s",
    "write_project",
]
