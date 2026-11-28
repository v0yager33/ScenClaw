"""Finite scenario preferences shared by authenticated message/session adapters."""
from __future__ import annotations

from typing import Any

SCENARIO_OPTIONS_METADATA_KEY = "scenario_generation_options"
GENERATION_MODES = ("ir_compile", "llm_direct", "llm_from_ir")
CODEGEN_STRATEGIES = ("react", "self-ask", "step-back", "verify", "breadth")
_OPTION_KEYS = frozenset({"generation_mode", "codegen_strategy", "runtime_validate"})
_UNSET = object()


class ScenarioOptionsError(ValueError):
    """Only static reasons/messages, never echo rejected input or credentials."""

    def __init__(self, reason: str, message: str):
        self.reason = reason
        super().__init__(message)


def validate_scenario_options(value: Any) -> dict[str, Any]:
    """Validate exactly three optional fields; return a fresh, complete preference."""
    if not isinstance(value, dict):
        raise ScenarioOptionsError("malformed", "scenario_options must be an object")
    if set(value) - _OPTION_KEYS:
        raise ScenarioOptionsError("unknown_fields", "Only generation_mode, codegen_strategy and runtime_validate are accepted")
    mode = value.get("generation_mode", "ir_compile")
    strategy = value.get("codegen_strategy", "react")
    runtime = value.get("runtime_validate", False)
    if not isinstance(mode, str) or mode not in GENERATION_MODES:
        raise ScenarioOptionsError("unknown_generation_mode", "Unknown generation_mode")
    if not isinstance(strategy, str) or strategy not in CODEGEN_STRATEGIES:
        raise ScenarioOptionsError("unknown_codegen_strategy", "Unknown codegen_strategy")
    if type(runtime) is not bool:
        raise ScenarioOptionsError("invalid_runtime_validate", "runtime_validate must be a boolean")
    if strategy != "react" and mode != "llm_direct":
        raise ScenarioOptionsError("strategy_requires_llm_direct", "Non-react codegen_strategy requires llm_direct")
    if mode == "ir_compile" and runtime:
        raise ScenarioOptionsError("runtime_requires_llm", "runtime_validate requires an LLM code generation mode")
    return {"generation_mode": mode, "codegen_strategy": strategy, "runtime_validate": runtime}


def get_scenario_options(metadata: dict[str, Any]) -> dict[str, Any] | None:
    """Read only the dedicated key; absence preserves legacy tool defaults."""
    if SCENARIO_OPTIONS_METADATA_KEY not in metadata:
        return None
    return validate_scenario_options(metadata[SCENARIO_OPTIONS_METADATA_KEY])


def legacy_scenario_generation_error() -> str | None:
    """Reject legacy artifact entrypoints when task-local UI options are present."""
    from nanobot.agent.tools.context import current_request_context

    ctx = current_request_context()
    if ctx is None:
        return None
    try:
        options = get_scenario_options(ctx.metadata)
    except ScenarioOptionsError:
        return (
            "Error: 界面想定生成选项无效，请检查选项后读取冻结COA并使用nl_to_afsim；"
            "不可用旧模板工具绕过选择"
        )
    if options is None:
        return None
    # All three modes use nl_to_afsim, including ir_compile with ScenarioIR input.
    return (
        "Error: 界面已选择想定生成模式，请读取冻结COA并使用nl_to_afsim；"
        "不可用旧模板工具绕过选择"
    )


def bind_scenario_options(
    message_metadata: dict[str, Any],
    session_metadata: dict[str, Any] | None = None,
    *,
    scenario_options: Any = _UNSET,
) -> dict[str, Any] | None:
    """Attach explicit/inherited options after authorization by the caller.

    Explicit options replace (not merge with) session preferences. Omission
    inherits only a validated saved preference, never creates a legacy default.
    Independent copies prevent a message from mutating the saved preference.
    """
    explicit = scenario_options is not _UNSET
    options = (validate_scenario_options(scenario_options) if explicit
               else get_scenario_options(session_metadata) if session_metadata is not None else None)
    if options is not None:
        # Runtime permission belongs to this explicit turn, not to saved preferences.
        if not explicit:
            options = {**options, "runtime_validate": False}
        message_metadata[SCENARIO_OPTIONS_METADATA_KEY] = dict(options)
        if explicit and session_metadata is not None:
            session_metadata[SCENARIO_OPTIONS_METADATA_KEY] = {**options, "runtime_validate": False}
    return options
