"""AFSIM 工具内部的多策略编排；不改变通用 Agent 主循环。"""
from __future__ import annotations

import copy
import difflib
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Callable

from nanobot.agent.tools.memory_store import MemoryStore
from nanobot.agent.tools.react_engine import DeepSeekClient, ReActEngine
from nanobot.trajectory.core import emit, scope
from nanobot.trajectory.instrumentation import run_scope
from nanobot.trajectory.react import action_scope

STRATEGIES = ("react", "self-ask", "step-back", "verify", "breadth")
MODES = ("classic", *STRATEGIES, "auto", "hybrid")
ACTIONS = {"generate", "validate", "analyze", "fix", "recall", "reflect", "stop"}
BRANCH_ACTIONS = {"fix", "validate", "analyze", "recall"}


@dataclass(frozen=True)
class OrchestrationOptions:
    """入口和引擎共用同一参数校验，避免直接 Python 调用绕过 schema。"""

    mode: str = "react"
    allowed_strategies: tuple[str, ...] = STRATEGIES
    max_rounds: int = 5
    max_llm_calls: int = 20
    breadth_width: int = 3
    max_tokens: int = 4096
    timeout_s: float = 120
    target_score: int = 85

    @classmethod
    def from_kwargs(cls, values: dict) -> OrchestrationOptions:
        mode = values.get("mode", "classic")
        if mode not in MODES:
            raise ValueError(f"不支持的 mode：{mode!r}")
        allowed = values.get("allowed_strategies", list(STRATEGIES))
        if not isinstance(allowed, (list, tuple)) or not allowed:
            raise ValueError("allowed_strategies 必须是非空策略列表")
        if any(not isinstance(item, str) or item not in STRATEGIES for item in allowed):
            raise ValueError(f"allowed_strategies 只能包含：{', '.join(STRATEGIES)}")
        numbers = {}
        for key, default, lower, upper in (
            ("max_rounds", 5, 1, None), ("max_llm_calls", 20, 1, None),
            ("breadth_width", 3, 1, 3), ("max_tokens", 4096, 1, None),
            ("target_score", 85, 0, 100),
        ):
            value = values.get(key, default)
            if type(value) is not int or value < lower or (upper is not None and value > upper):
                raise ValueError(f"{key} 必须是 {lower}..{upper or '无限制'} 范围内的整数")
            numbers[key] = value
        timeout = values.get("timeout_s", 120)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError("timeout_s 必须是正数")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout_s 必须是有限正数")
        return cls(mode, tuple(dict.fromkeys(allowed)), timeout_s=timeout, **numbers)


class OrchestrationError(Exception):
    """带终止原因的可报告错误。"""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def _hash(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


class AfsimOrchestrator(ReActEngine):
    """复用 ReAct 的工具/记忆接口，五种策略使用同一个受控执行器。"""

    SYSTEM = (
        "你是 AFSIM 工具编排器。只输出一个 JSON 对象。依据来源 COA 和真实工具反馈，"
        "不得改写实体、任务、坐标或执行范围，不得捏造验证或仿真结果。"
        "动作格式为 {\"action\":\"generate|validate|analyze|fix|recall|reflect|stop\","
        "\"input\":{}}；fix 只传真实问题的 rule_id，不可编造 issue。"
        "生成器使用服务提供的完整上下文，不需要复述参数。停止前必须验证当前产物。"
    )

    def __init__(self, llm: DeepSeekClient, tools: dict[str, Callable],
                 memory: MemoryStore, options: OrchestrationOptions):
        options = OrchestrationOptions.from_kwargs(vars(options))
        if options.mode == "classic":
            raise ValueError("classic 使用既有固定流水线，不进入模型编排引擎")
        super().__init__(llm, tools, memory, options.max_rounds, options.target_score)
        self.options = options
        self.raw_tools = tools

    def _reset(self, context: dict) -> None:
        self._context = copy.deepcopy(context)
        self._current_code = ""
        self._current_score = 0
        self._current_errors = 0
        self._current_issues = []
        self.version = 0
        self.validated_hash = ""
        self.review_hash = ""
        self.review_required = False
        self.review_passed = False
        self.verification_report: dict = {}
        self.best_verified: dict | None = None
        self.trajectory = []
        self.steps: list[dict] = []
        self.diagnostics: list[dict] = []
        self.strategy_history: list[dict] = []
        self.work: dict = {}
        self.selected = ""
        self.llm_calls = 0
        self.cycle = 0
        self.stagnant = 0
        self.score_trajectory: list[int] = []
        self.candidate_history: list[dict] = []
        self.last_thought = ""
        self.lessons: list[str] = []
        self.stop_requested = False
        self.memory.reset_short_term()

    def _state(self, *, include_code: bool = False) -> dict:
        state = {
            "scenario_name": self._context.get("scenario_name"),
            "version": self.version, "artifact_hash": _hash(self._current_code),
            "has_code": bool(self._current_code.strip()),
            "score": self._current_score, "errors": self._current_errors,
            "issues": self._current_issues, "validated": self._validated(),
            "review_required": self.review_required,
            "current_review_valid": bool(self.review_hash) and self.review_hash == _hash(self._current_code),
            "verification_report": self.verification_report,
            "stagnant_cycles": self.stagnant,
            "remaining_llm_calls": self.options.max_llm_calls - self.llm_calls,
            "memory": self.memory.get_short_term_summary(),
            "recent_observations": self.steps[-6:],
            "strategy_work": self.work,
        }
        if include_code:
            state["code"] = self._current_code
        return state

    def _validated(self) -> bool:
        return bool(self._current_code.strip()) and self.validated_hash == _hash(self._current_code)

    def _successful(self) -> bool:
        static_ok = (self._validated() and self._current_errors == 0
                     and self._current_score >= self.target_score)
        review_ok = (not self.review_required or (
            self.review_passed and self.review_hash == _hash(self._current_code)))
        return static_ok and review_ok

    def _set_code(self, code: str) -> None:
        if not isinstance(code, str) or not code.strip():
            raise OrchestrationError("tool_error", "生成或修复工具返回了空产物")
        if code != self._current_code:
            self._current_code = code
            self.version += 1
            self.validated_hash = ""
            self.review_hash = ""
            self.review_passed = False
            if self.verification_report:
                self.verification_report = {**self.verification_report, "confirmed": False,
                    "status": "review_invalidated", "current_artifact_hash": _hash(code)}
            self._current_score = 0
            self._current_errors = 0
            self._current_issues = []

    def _note(self, event: str, **data: Any) -> None:
        row = {"step": self.cycle, "strategy": self.selected, **data}
        emit(f"orchestration_{event}", row)
        if event in {"format_error", "llm_error", "tool_error"}:
            self.diagnostics.append({"event": event, **row})
        if event == "candidate":
            self.candidate_history.append(row)

    def _ask(self, phase: str, instructions: str, data: dict,
             check: Callable[[dict], Any]) -> Any:
        messages = [
            {"role": "system", "content": self.SYSTEM},
            {"role": "user", "content": json.dumps(
                {"phase": phase, "instructions": instructions, **data}, ensure_ascii=False)},
        ]
        for attempt in range(2):
            if self.llm_calls >= self.options.max_llm_calls:
                raise OrchestrationError("budget_exhausted", "总模型调用预算已耗尽")
            self.llm_calls += 1
            try:
                text = self.llm.chat(messages, max_tokens=self.options.max_tokens, json_object=True)
            except Exception as exc:
                self._note("llm_error", phase=phase, error=str(exc))
                raise OrchestrationError("llm_error", str(exc)) from exc
            try:
                if getattr(self.llm, "last_finish_reason", None) == "length":
                    raise ValueError("模型输出被截断，不能接受为完整决策")
                payload = json.loads(text)
                if not isinstance(payload, dict):
                    raise ValueError("回复必须是 JSON 对象")
                return check(payload)
            except (ValueError, TypeError, KeyError) as exc:
                self._note("format_error", phase=phase, error=str(exc), response=text)
                if attempt:
                    raise OrchestrationError("format_error", str(exc)) from exc
                messages.extend([
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"格式错误：{exc}。按约定重写 JSON，不改变任务范围。"},
                ])
        raise AssertionError("不可达分支")

    @staticmethod
    def _actions(payload: dict, *, branch: bool = False) -> list[dict]:
        actions = payload["actions"]
        if not isinstance(actions, list) or not 1 <= len(actions) <= 3:
            raise ValueError("actions 必须包含 1–3 个动作")
        result = []
        fields = {
            "generate": set(), "validate": {"code"}, "analyze": set(),
            "fix": {"rule_id"}, "recall": {"rule_id", "context"},
            "reflect": {"key_lessons"}, "stop": set(),
        }
        for item in actions:
            if not isinstance(item, dict) or item.get("action") not in ACTIONS:
                raise ValueError("动作不在允许集合内")
            name = item["action"]
            if branch and name not in BRANCH_ACTIONS:
                raise ValueError("候选分支只允许修复、验证和只读查询")
            inputs = item.get("input", {})
            if not isinstance(inputs, dict) or set(inputs) - fields[name]:
                raise ValueError(f"{name} 包含不允许的输入字段")
            if name == "fix" and (not isinstance(inputs.get("rule_id"), str) or not inputs["rule_id"]):
                raise ValueError("fix 必须指定非空 rule_id")
            if name == "recall" and any(not isinstance(v, str) for v in inputs.values()):
                raise ValueError("recall 的参数必须是字符串")
            if name == "validate" and "code" in inputs and not isinstance(inputs["code"], str):
                raise ValueError("validate.code 必须是字符串")
            if name == "reflect" and (not isinstance(inputs.get("key_lessons", []), list)
                                      or any(not isinstance(x, str) for x in inputs.get("key_lessons", []))):
                raise ValueError("key_lessons 必须是字符串列表")
            result.append({"action": name, "input": inputs})
        if branch and not any(item["action"] == "fix" for item in result):
            raise ValueError("候选必须含修复动作，不能重复确定性生成")
        return result

    @action_scope
    def _execute_action(self, action: str, action_input: dict, step: int) -> str:
        try:
            if action == "generate":
                ctx = self._context
                value = self.tools["generate"](*copy.deepcopy((
                    ctx.get("coa_data", {}), ctx.get("coords", {}), ctx.get("matches", {}),
                    ctx.get("scenario_name", "generated"), ctx.get("end_time", 21600))))
                code = value.get("scenario_code") if isinstance(value, dict) else value
                self._set_code(code)
                return f"生成 {len(code.splitlines())} 行；需要验证当前版本"
            if action == "validate":
                if "code" in action_input and action_input["code"] != self._current_code:
                    raise ValueError("只能验证当前产物，拒绝外部代码")
                self._validate()
                return f"真实静态验证：score={self._current_score}, errors={self._current_errors}"
            if action == "fix":
                return self._fix(action_input["rule_id"], step)
            if action == "analyze":
                return self._do_analyze({})
            if action == "recall":
                return self._do_recall(action_input)
            if action == "reflect":
                self.lessons.extend(action_input.get("key_lessons", []))
                return "已暂存经验，运行终止时统一持久化一次"
            if action == "stop":
                self.stop_requested = True
                return "模型请求停止；仍需检查当前版本的实际验证和审查"
            raise ValueError(f"未知动作：{action}")
        except OrchestrationError:
            raise
        except Exception as exc:
            self._note("tool_error", action=action, error=str(exc))
            raise OrchestrationError("tool_error", str(exc)) from exc

    def _validate(self) -> None:
        if not self._current_code.strip():
            raise ValueError("没有可验证的产物")
        value = self.tools["validate"](self._current_code)
        data = json.loads(value) if isinstance(value, str) else value
        if not isinstance(data, dict) or not isinstance(data.get("summary"), dict):
            raise ValueError("验证器缺少真实 summary")
        score, errors = data.get("score"), data["summary"].get("errors")
        issues = data.get("issues")
        if (isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(score) or not 0 <= score <= 100
                or type(errors) is not int or errors < 0
                or not isinstance(issues, list) or any(not isinstance(i, dict) for i in issues)):
            raise ValueError("验证器返回的 score/errors/issues 不合法")
        self._current_score, self._current_errors = score, errors
        self._current_issues = copy.deepcopy(issues)
        self.validated_hash = _hash(self._current_code)
        self.score_trajectory.append(score)
        snapshot = {"scenario_code": self._current_code, "artifact_hash": self.validated_hash,
                    "score": score, "errors": errors, "issues": copy.deepcopy(issues)}
        if self.best_verified is None or (errors, -score) < (
                self.best_verified["errors"], -self.best_verified["score"]):
            self.best_verified = snapshot

    def _fix(self, rule: str, step: int) -> str:
        if not self._validated():
            self._validate()
        issue = next((i for i in self._current_issues if i.get("rule") == rule), None)
        if issue is None:
            raise ValueError(f"修复必须引用当前验证的真实问题：{rule}")
        before, score = self._current_code, self._current_score
        value = self.tools["fix"](before, copy.deepcopy(issue))
        code = value[0] if isinstance(value, tuple) else (
            value.get("code") if isinstance(value, dict) else value)
        self._set_code(code)
        self._validate()
        changed = before != code
        self.memory.record_short_term(step, rule, f"fix_{rule}", changed and self._current_score >= score,
                                      score, self._current_score)
        return f"修复 {rule}：changed={changed}, score={score}→{self._current_score}"

    def _execute(self, actions: list[dict]) -> None:
        for action in actions:
            row = {"step": self.cycle, "strategy": self.selected,
                   "thought": self.last_thought, "action": action["action"],
                   "action_input": action["input"]}
            try:
                row["observation"] = self._execute_action(action["action"], action["input"], self.cycle)
            except OrchestrationError as exc:
                self.steps.append({**row, "observation": str(exc), "status": "error"})
                raise
            self.steps.append(row)
            if self.stop_requested:
                break

    def _ensure_baseline(self) -> None:
        if not self._current_code:
            self._execute([{"action": "generate", "input": {}}])
        if not self._validated():
            self._execute([{"action": "validate", "input": {}}])

    def _route(self, task: str) -> None:
        def check(payload):
            choice, reason = payload["strategy"], payload["reason"]
            if choice == "keep" and self.selected:
                choice = self.selected
            if choice not in self.options.allowed_strategies or not isinstance(reason, str) or not reason.strip():
                raise ValueError("路由必须选择允许策略并提供理由；首轮不能 keep")
            return choice, reason
        choice, reason = self._ask("route", (
            "选择当前合适的策略，返回 {strategy,reason}。react逐步行动；self-ask分解子问题；"
            "step-back抽象约束；verify独立审查；breadth探索不同修复。已有策略可 keep，"
            "没有预定切换链。"), {"task": task, "allowed_strategies": self.options.allowed_strategies,
                                  "current_strategy": self.selected, "source": self._context,
                                  "state": self._state()}, check)
        self._select(choice, reason)

    def _select(self, choice: str, reason: str) -> None:
        changed = bool(self.selected and choice != self.selected)
        self.selected = choice
        if choice == "verify":
            self.review_required = True
        row = {"step": self.cycle, "strategy": choice, "reason": reason, "switch": changed}
        self.strategy_history.append(row)
        self._note("strategy", **row)

    def _decision(self, phase: str, task: str, extra: dict | None = None) -> None:
        def check(payload):
            thought = payload.get("thought", "")
            if not isinstance(thought, str):
                raise ValueError("thought 必须是字符串")
            return thought, self._actions(payload)
        self.last_thought, actions = self._ask(
            phase, "根据真实观察决定下一步，返回 {thought:简短决策理由,actions:[动作,...]}，最多3个。",
            {"task": task, "source": self._context, "state": self._state(), **(extra or {})}, check)
        self._execute(actions)

    @staticmethod
    def _questions(payload: dict) -> list[dict]:
        questions = payload["questions"]
        if not isinstance(questions, list) or not 1 <= len(questions) <= 3:
            raise ValueError("questions 必须有1–3个子问题")
        pending, ordered, seen = {}, [], set()
        for q in questions:
            if not isinstance(q, dict) or not isinstance(q.get("id"), str) or not q["id"]:
                raise ValueError("子问题必须有非空 id")
            if q["id"] in pending or not isinstance(q.get("question"), str) or not q["question"].strip():
                raise ValueError("子问题 id 重复或问题为空")
            deps = q.get("depends_on", [])
            if not isinstance(deps, list) or any(not isinstance(d, str) for d in deps):
                raise ValueError("depends_on 必须是 id 列表")
            pending[q["id"]] = {**q, "depends_on": deps}
        while pending:
            ready = [q for q in pending.values() if set(q["depends_on"]) <= seen]
            if not ready:
                raise ValueError("子问题依赖有环或引用不存在的 id")
            for q in ready:
                seen.add(q["id"])
                ordered.append(pending.pop(q["id"]))
        return ordered

    def _self_ask(self, task: str) -> None:
        questions = self._ask("self-ask:decompose", (
            "分解成最多3个子问题，返回 {questions:[{id,question,depends_on:[]}]}。"),
            {"task": task, "source": self._context, "state": self._state()}, self._questions)
        answers = {}
        for q in questions:
            self._ensure_baseline()
            def check(payload):
                answer = payload["answer"]
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("answer 必须是非空字符串")
                return answer
            answers[q["id"]] = self._ask("self-ask:answer", "根据来源和真实反馈回答，返回 {answer}。",
                {"question": q, "dependency_answers": {d: answers[d] for d in q["depends_on"]},
                 "source": self._context, "state": self._state()}, check)
        self.work["self-ask"] = {"questions": questions, "answers": answers}
        self._decision("self-ask:synthesize", task, self.work["self-ask"])
        if self._current_code and not self._validated():
            self._execute([{"action": "validate", "input": {}}])

    def _step_back(self, task: str) -> None:
        work = self.work.get("step-back")
        if work is None or (self.stagnant >= 2 and self.cycle - work["cycle"] >= 2):
            def check(payload):
                principles = payload["principles"]
                if (not isinstance(principles, list) or not 1 <= len(principles) <= 8
                        or any(not isinstance(p, str) or not p.strip() for p in principles)):
                    raise ValueError("principles 必须有1–8条非空原则")
                return principles
            principles = self._ask("step-back:abstract", "先提炼全局约束，返回 {principles:[...]}。",
                {"task": task, "source": self._context, "state": self._state()}, check)
            self.work["step-back"] = {"principles": principles, "cycle": self.cycle}
        self._decision("step-back:act", task, self.work["step-back"])

    def _verify(self, task: str) -> None:
        if "verify" not in self.work:
            def checklist(payload):
                checks = payload["checks"]
                if not isinstance(checks, list) or not 1 <= len(checks) <= 8:
                    raise ValueError("checks 必须有1–8项")
                ids = []
                for item in checks:
                    if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
                            or not item["id"] or not isinstance(item.get("criterion"), str)
                            or not item["criterion"].strip()):
                        raise ValueError("检查项需要非空 id 和 criterion")
                    ids.append(item["id"])
                if len(set(ids)) != len(ids):
                    raise ValueError("检查项 id 重复")
                return checks
            self.work["verify"] = self._ask("verify:checklist", (
                "独立根据COA列检查项，不查看候选代码；返回 {checks:[{id,criterion}]}。"
                "只审查静态产物和来源一致性，不宣称已运行仿真。"),
                {"task": task, "source": self._context}, checklist)
        self._ensure_baseline()
        expected = {c["id"] for c in self.work["verify"]}
        def review(payload):
            checks = payload["checks"]
            if not isinstance(checks, list) or len(checks) != len(expected):
                raise ValueError("必须审查全部检查项")
            ids = set()
            for item in checks:
                if (not isinstance(item, dict) or item.get("id") not in expected
                        or item["id"] in ids or item.get("status") not in {"pass", "fail", "unknown"}
                        or not isinstance(item.get("evidence"), str) or not item["evidence"].strip()):
                    raise ValueError("检查结论需独立 id、pass/fail/unknown 和证据")
                ids.add(item["id"])
            actions = self._actions(payload) if payload.get("actions") else []
            if any(a["action"] not in BRANCH_ACTIONS for a in actions):
                raise ValueError("审查修正只允许真实问题修复和只读查询")
            return checks, actions
        checks, actions = self._ask("verify:review", (
            "独立对照清单和真实验证逐项审查。返回 {checks:[{id,status,evidence}],actions:[]}。"
            "有问题时可提出针对真实rule_id的修复；无法确认用unknown。分数只来自工具。"),
            {"task": task, "source": self._context, "checklist": self.work["verify"],
             "state": self._state(include_code=True)}, review)
        self.review_hash = _hash(self._current_code)
        self.review_passed = all(item["status"] == "pass" for item in checks)
        self.verification_report = {"artifact_hash": self.review_hash, "source": "model_review",
                                    "checks": checks, "confirmed": self.review_passed,
                                    "runtime_verified": False}
        self._note("review", report=self.verification_report)
        self._execute(actions)

    def _breadth(self, task: str) -> None:
        self._ensure_baseline()
        if self._successful():
            return
        def candidates(payload):
            items = payload["candidates"]
            if not isinstance(items, list) or not 1 <= len(items) <= self.options.breadth_width:
                raise ValueError(f"candidates 数量必须是1–{self.options.breadth_width}")
            return [self._actions(item, branch=True) for item in items]
        variants = self._ask("breadth:candidates", (
            "从同一基线提出不同修复顺序或问题子集，返回 {candidates:[{actions:[...]}]}。"
            "每个最多3个动作；只修复真实rule_id，不修改来源参数，不重复generate。"),
            {"task": task, "state": self._state(), "width": self.options.breadth_width}, candidates)
        base = self._current_code
        best_rank = (self._current_errors, -self._current_score, 0)
        best, best_idx = None, None
        seen_actions, seen_codes = set(), {_hash(base)}
        for idx, actions in enumerate(variants):
            signature = json.dumps(actions, sort_keys=True)
            if signature in seen_actions:
                continue
            seen_actions.add(signature)
            branch = AfsimOrchestrator(self.llm, self.raw_tools, MemoryStore(), self.options)
            branch._reset(self._context)
            branch.memory = copy.deepcopy(self.memory)
            branch.memory.persist_path = None
            for attr in ("_current_code", "_current_score", "_current_errors", "_current_issues",
                         "version", "validated_hash", "review_hash", "review_required", "review_passed"):
                setattr(branch, attr, copy.deepcopy(getattr(self, attr)))
            branch.cycle, branch.selected = self.cycle, "breadth"
            try:
                with scope(candidate_id=idx):
                    branch._execute(actions)
                    branch._execute([{"action": "validate", "input": {}}])
            except OrchestrationError as exc:
                self.steps.extend({**s, "candidate_id": idx} for s in branch.steps)
                self.diagnostics.extend(branch.diagnostics)
                self._note("candidate", candidate_id=idx, error=str(exc), accepted=False)
                continue
            self.steps.extend({**s, "candidate_id": idx} for s in branch.steps)
            digest = _hash(branch._current_code)
            if digest in seen_codes:
                self._note("candidate", candidate_id=idx, duplicate=True, artifact_hash=digest,
                           accepted=False)
                continue
            seen_codes.add(digest)
            changes = sum(line.startswith(("+ ", "- ")) for line in difflib.ndiff(
                base.splitlines(), branch._current_code.splitlines()))
            rank = (branch._current_errors, -branch._current_score, changes)
            self._note("candidate", candidate_id=idx, artifact_hash=digest,
                       score=branch._current_score, errors=branch._current_errors,
                       changes=changes, accepted=False)
            if rank < best_rank:
                best, best_idx, best_rank = branch, idx, rank
        if best is not None:
            for row in self.candidate_history:
                if row["step"] == self.cycle and row["candidate_id"] == best_idx:
                    row["accepted"] = True
            self._note("candidate_selected", candidate_id=best_idx,
                       artifact_hash=_hash(best._current_code))
            self._set_code(best._current_code)
            self._current_score, self._current_errors = best._current_score, best._current_errors
            self._current_issues = best._current_issues
            self.validated_hash = best.validated_hash
            self.score_trajectory.append(self._current_score)
            self.memory._short_term = best.memory._short_term
            self.memory._attempted_signatures = best.memory._attempted_signatures
            if best.best_verified is not None and (self.best_verified is None or best_rank[:2] < (
                    self.best_verified["errors"], -self.best_verified["score"])):
                self.best_verified = best.best_verified

    @run_scope("AfsimOrchestrator")
    def run(self, task: str, context: dict) -> dict:
        self._reset(context)
        reason = "max_rounds"
        handlers = {"react": lambda t: self._decision("react:act", t),
                    "self-ask": self._self_ask, "step-back": self._step_back,
                    "verify": self._verify, "breadth": self._breadth}
        try:
            for cycle in range(1, self.options.max_rounds + 1):
                self.cycle = cycle
                if self.options.mode == "hybrid" or (self.options.mode == "auto" and not self.selected):
                    self._route(task)
                elif not self.selected:
                    self._select(self.options.mode, "调用方指定固定策略")
                before = ((self.best_verified["errors"], -self.best_verified["score"])
                          if self.best_verified is not None else None)
                handlers[self.selected](task)
                if self._successful():
                    reason = "success"
                    break
                if self.stop_requested:
                    reason = "model_stop_unverified"
                    break
                after = ((self.best_verified["errors"], -self.best_verified["score"])
                         if self.best_verified is not None else None)
                self.stagnant = self.stagnant + 1 if before == after else 0
        except OrchestrationError as exc:
            reason = exc.reason
            self.diagnostics.append({"event": "termination", "reason": reason, "error": str(exc)})
        except Exception as exc:
            reason = "tool_error"
            self._note("tool_error", error=str(exc))
        success = reason == "success" and self._successful()
        if self.review_required and not self._successful():
            self.verification_report = {**self.verification_report, "confirmed": False,
                "current_artifact_hash": _hash(self._current_code),
                "current_review_valid": self.review_hash == _hash(self._current_code),
                "status": "review_unconfirmed"}
            if reason == "max_rounds":
                reason = "review_unconfirmed"
        if self.steps:
            try:
                self.memory.reflect_and_store(
                    scenario_type=context.get("scenario_name", "unknown"),
                    total_rounds=len(self.memory._short_term),
                    final_score=self._current_score, converged=success, key_lessons=self.lessons or None)
            except Exception as exc:
                self.diagnostics.append({"event": "memory_error", "error": str(exc)})
        return {
            "mode": self.options.mode, "requested_mode": self.options.mode,
            "selected_strategy": self.selected or None, "strategy_history": self.strategy_history,
            "success": success, "termination_reason": reason, "scenario_code": self._current_code,
            "scenario_name": context.get("scenario_name", "generated"),
            "final_score": self._current_score, "final_errors": self._current_errors,
            "total_steps": len(self.steps), "trajectory": self.steps, "reflections": self.lessons,
            "memory_stats": self.memory.get_stats(), "llm_calls": self.llm_calls,
            "budget": {"max_llm_calls": self.options.max_llm_calls,
                       "remaining_llm_calls": self.options.max_llm_calls - self.llm_calls,
                       "max_rounds": self.options.max_rounds, "cycles_used": self.cycle},
            "validation_scope": "scenario_static_rules", "runtime_verified": False,
            "validated_artifact_hash": self.validated_hash, "artifact_hash": _hash(self._current_code),
            "verification_report": self.verification_report, "best_verified": self.best_verified,
            "diagnostics": self.diagnostics, "score_trajectory": self.score_trajectory,
            "candidate_history": self.candidate_history,
        }
