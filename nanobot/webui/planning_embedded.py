"""In-process MissionOrch adapter. No standalone credentials, RAG, or model router."""
from __future__ import annotations

import asyncio
import copy
import importlib
import json
import re
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from nanobot.config.loader import load_config, resolve_config_env_vars
from nanobot.config.schema import Config, PlanningConfig
from nanobot.webui.planning_client import PlanningClientError
from nanobot.webui.planning_store import PlanningStore, digest, identifier, timestamp

_PLANNER_ROOT = Path(__file__).resolve().parents[2] / "task_planning"
# The checkout is a namespace package: no sys.path mutation or global monkeypatches.
_PACKAGE = "task_planning.src.missionorch"
_ACTIVE = {"queued", "running"}
_MESSAGES = {
    "not_configured": "当前模型提供商尚未配置",
    "dependency_missing": "内置规划依赖或子模块未就绪",
    "generation_failed": "模型规划失败，请检查模型服务",
    "unparseable_plan": "模型输出无法解析为有效规划矩阵；未生成替代方案",
    "invalid_references": "规划存在重复 ID 或悬空引用",
    "timed_out": "规划作业超时",
    "interrupted": "规划进程已结束，作业未自动重放",
}


def planner_modules():
    try:
        module = importlib.import_module(_PACKAGE)
        if not (_PLANNER_ROOT / "config/agents.yaml").is_file():
            raise ImportError
        for role in ("planner", "judge", "reflector"):
            if not (_PLANNER_ROOT / f"src/missionorch/prompts/{role}.txt").is_file():
                raise ImportError
        return module
    except (ImportError, OSError):
        raise PlanningClientError("dependency_missing", _MESSAGES["dependency_missing"], 503) from None


def resolved_provider_config(config: Config) -> tuple[Config, object]:
    """Resolve only the selected provider in memory; leave unrelated secret refs alone."""
    try:
        preset = config.resolve_preset()
        name = config.get_provider_name(preset.model, preset=preset)
        provider = config.get_provider(preset.model, preset=preset)
        if not name or provider is None or not preset.model.strip():
            raise ValueError
        resolved = resolve_config_env_vars(provider.model_copy(deep=True))
        providers = config.providers.model_copy(deep=True)
        setattr(providers, name, resolved)
        current = config.model_copy(update={"providers": providers})
        from nanobot.providers.registry import find_by_name

        spec = find_by_name(name)
        if spec and spec.is_transcription_only:
            raise ValueError
        if spec and spec.is_oauth:
            from nanobot.webui.settings_api import _oauth_provider_status
            if not _oauth_provider_status(spec)["configured"]:
                raise ValueError
        elif spec is None:
            if not resolved.api_base:
                raise ValueError
        elif spec.backend == "bedrock":
            pass  # AWS's normal credential chain is resolved by its provider on generation.
        elif spec and (spec.is_local or spec.is_direct or spec.backend == "azure_openai"):
            if not current.get_api_base(preset.model, preset=preset):
                raise ValueError
        elif not resolved.api_key.strip():
            raise ValueError
        return current, preset
    except Exception:
        raise PlanningClientError("not_configured", _MESSAGES["not_configured"], 503) from None


def check_embedded(config: Config) -> dict:
    """Read-only readiness: never construct a provider, create a job, or call a model."""
    result = {"backend": "embedded", "enabled": config.planning.enabled,
              "available": False, "error": None}
    if not config.planning.enabled:
        return {**result, "error": "disabled"}
    try:
        planner_modules()
        resolved_provider_config(config)
    except PlanningClientError as exc:
        return {**result, "error": exc.code}
    except Exception:
        return {**result, "error": "dependency_missing"}
    return {**result, "available": True}


class ProviderChatModel:
    """MissionOrch expects text; ScenClaw providers return LLMResponse."""

    def __init__(self, provider, preset):
        self.provider, self.preset = provider, preset
        self.failed = False

    async def chat(self, messages, temperature=None):
        try:
            response = await self.provider.chat(
                messages=messages, tools=None, model=self.preset.model,
                max_tokens=self.preset.max_tokens,
                temperature=self.preset.temperature if temperature is None else temperature,
                reasoning_effort=self.preset.reasoning_effort,
            )
            if (response.finish_reason == "error" or response.tool_calls
                    or not isinstance(response.content, str) or not response.content.strip()):
                raise ValueError
            return response.content
        except asyncio.CancelledError:
            raise
        except Exception:
            self.failed = True
            raise PlanningClientError("generation_failed", _MESSAGES["generation_failed"], 502) from None


def _structure_error(code: str, errors: list[dict]) -> PlanningClientError:
    error = PlanningClientError(code, _MESSAGES[code])
    # Counts and static categories only: never expose source labels or exception text.
    error.validation = {"valid": False, "errors": errors, "warnings": [],
                        "scope": "structure_only"}
    return error


def _validate_coa(coa) -> list[dict]:
    phases = {phase.phase_id: phase for phase in coa.phases}
    units = {unit.unit_id: unit for unit in coa.units}
    if not phases or not units or not coa.matrix:
        raise _structure_error("unparseable_plan", [{"code": "missing_matrix", "count": 1}])
    errors = []

    def issue(code, count):
        if count:
            errors.append({"code": code, "count": count})

    for items, field, kind in ((coa.phases, "phase_id", "phase"),
                               (coa.units, "unit_id", "unit"),
                               (coa.effects_chain, "effect_id", "effect"),
                               (coa.decision_points, "dp_id", "decision")):
        ids = [getattr(item, field) for item in items]
        issue(f"duplicate_{kind}_id", len(ids) - len(set(ids)))
        issue("empty_id", sum(not value.strip() for value in ids))
    issue("unknown_effect_unit", sum(
        len(set(effect.achieved_by) - units.keys()) for effect in coa.effects_chain))
    issue("unknown_decision_phase", sum(point.phase_id not in phases for point in coa.decision_points))
    cells, tasks = set(), []
    duplicate_cells = invalid_cells = empty_actions = 0
    for cell in coa.matrix:
        pair = (cell.phase_id, cell.unit_id)
        if pair in cells:
            duplicate_cells += 1
            continue
        if cell.phase_id not in phases or cell.unit_id not in units:
            invalid_cells += 1
            continue
        cells.add(pair)
        for index, text in enumerate(cell.actions):
            if not text.strip():
                empty_actions += 1
                continue
            tasks.append({
                "id": f"{quote(cell.phase_id, safe='')}:{quote(cell.unit_id, safe='')}:{index}",
                "phase_id": cell.phase_id, "phase_name": phases[cell.phase_id].name,
                "unit_id": cell.unit_id, "unit_name": units[cell.unit_id].name,
                "action_index": index, "text": text,
            })
    issue("duplicate_matrix_cell", duplicate_cells)
    issue("invalid_matrix_reference", invalid_cells)
    issue("empty_action", empty_actions)
    if errors:
        raise _structure_error("invalid_references", errors)
    if not tasks:
        raise _structure_error("unparseable_plan", [{"code": "missing_actions", "count": 1}])
    return tasks


def _selected_snapshot(markdown, parser, coa, selected: set[str], note: str) -> str:
    """Replace only matrix action cells; retain phase/unit context and all original IDs."""
    sections = parser._split_sections(markdown)
    matrix_key = next(key for key in sections if "矩阵" in key or "coa matrix" in key.lower())
    lines = markdown.split("\n")
    inside, header_seen, unit_index = False, False, 0
    for line_index, line in enumerate(lines):
        heading = re.match(r"^##\s+(.+)", line)
        if heading:
            inside = heading.group(1).strip() == matrix_key
            continue
        if not inside or "|" not in line:
            continue
        cells = parser._split_table_row(line)
        if not header_seen:
            header_seen = True
            continue
        if parser._is_separator_row(cells) or not cells[0].strip():
            continue
        unit = coa.units[unit_index]
        unit_index += 1
        filtered = []
        for phase in coa.phases:
            actions = coa.get_actions(unit.unit_id, phase.phase_id)
            chosen = [f"{idx + 1}. {text}" for idx, text in enumerate(actions)
                      if f"{quote(phase.phase_id, safe='')}:{quote(unit.unit_id, safe='')}:{idx}" in selected]
            filtered.append("<br>".join(chosen) or "—")
        lines[line_index] = "| " + " | ".join([cells[0], *filtered]) + " |"
    return note + "\n\n" + "\n".join(lines)


class EmbeddedPlanningClient:
    """Bounded, durable, idempotent jobs. Restart never silently replays model calls."""

    def __init__(self, config: PlanningConfig, *, workspace_path: Path,
                 config_loader=load_config, provider_factory=None, max_pending=8,
                 max_jobs=128, workers=2):
        self.config = config
        self.workspace = workspace_path.resolve()
        self.config_loader = config_loader
        self.provider_factory = provider_factory
        self.max_pending, self.max_jobs = max_pending, max_jobs
        self.store = PlanningStore(config.max_payload_bytes)
        self.jobs: dict[str, dict] = {}
        self.by_request: dict[str, str] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self.lock = asyncio.Lock()
        self.slots = asyncio.Semaphore(workers)
        self.closed = False
        self._loaded = False

    def _persist(self, job):
        self.store._write(self.workspace, f".nanobot/planning_jobs/{job['job_id']}.json", job)

    def _load(self):
        if self._loaded:
            return
        directory = self.store.path(self.workspace, ".nanobot/planning_jobs")
        if directory.exists():
            files = list(directory.glob("*.json"))
            if len(files) > self.max_jobs:
                raise PlanningClientError("queue_full", "规划作业存储已满", 503)
            for path in files:
                job_id = identifier(path.stem)
                job = self.store._read(self.workspace, f".nanobot/planning_jobs/{job_id}.json")
                if (job.get("job_id") != job_id or job.get("input_hash") != digest(job["mission"])
                        or job.get("request_id") in self.by_request):
                    raise PlanningClientError("content_mismatch", "规划作业存储校验失败", 409)
                if job["status"] in _ACTIVE:
                    self._status(job, "interrupted", "interrupted")
                self.jobs[job_id] = job
                self.by_request[job["request_id"]] = job_id
        self._loaded = True

    def _status(self, job, status, error=None):
        job.update(status=status, updated_at=timestamp())
        job["logs"] = (job.get("logs", []) + [{"at": timestamp(), "message": status}])[-100:]
        if error:
            job["error"] = {"code": error, "message": _MESSAGES.get(error, "规划作业失败")}
        self._persist(job)

    async def prepare(self, markdown: str, selected_task_ids: list[str] | None = None) -> dict:
        if not self.config.enabled or self.closed:
            raise PlanningClientError("not_configured", "任务规划未启用或已结束", 503)
        if not isinstance(markdown, str) or not markdown.strip():
            raise PlanningClientError("unparseable_plan", _MESSAGES["unparseable_plan"])
        if len(markdown.encode("utf-8")) > self.config.max_payload_bytes:
            raise PlanningClientError("payload_too_large", "规划正文超过内容上限", 413)
        module = planner_modules()
        parser = module.COATableParser()
        try:
            coa = parser.parse(markdown)
        except Exception as exc:
            category = "ambiguous_alias" if str(exc) == "Ambiguous COA reference alias" else "unparseable_plan"
            raise _structure_error("unparseable_plan", [{"code": category, "count": 1}]) from None
        tasks = _validate_coa(coa)
        ids = [task["id"] for task in tasks]
        if selected_task_ids is not None and (
                not isinstance(selected_task_ids, list) or not selected_task_ids
                or any(not isinstance(item, str) for item in selected_task_ids)
                or len(set(selected_task_ids)) != len(selected_task_ids)
                or not set(selected_task_ids).issubset(ids)):
            raise PlanningClientError("invalid_selection", "请选择有效且不重复的行动")
        selection = ids if selected_task_ids is None else [item for item in ids if item in selected_task_ids]
        note = ("执行范围：完整规划；结构解析不代表模型评估通过或真实仿真通过。" if selected_task_ids is None else
                "执行范围：仅所选行动。未选单元格为空，不得恢复未选行动；阶段、效果、决策点和风险仅作为上下文，"
                "不得据此增补执行范围。结构解析不代表模型评估通过或真实仿真通过。")
        snapshot = markdown if selected_task_ids is None else _selected_snapshot(markdown, parser, coa, set(selection), note)
        if len(snapshot.encode("utf-8")) > self.config.max_payload_bytes:
            raise PlanningClientError("payload_too_large", "规划快照超过内容上限", 413)
        # Parser's default coa_id is wall-clock based; bind this representation to its source.
        coa.coa_id = "COA-" + digest(markdown)[:24]
        return {"markdown": markdown, "content_hash": digest(markdown),
                "coa": coa.model_dump(mode="json"), "tasks": tasks,
                "validation": {"valid": True, "errors": [], "warnings": [],
                               "scope": "structure_only"},
                "snapshot_markdown": snapshot, "snapshot_hash": digest(snapshot),
                "selected_task_ids": selection, "selection_note": note}

    async def request(self, method: str, path: str, data: dict | None = None) -> dict:
        if not self.config.enabled:
            raise PlanningClientError("not_configured", "任务规划未启用", 503)
        if self.closed:
            raise PlanningClientError("interrupted", _MESSAGES["interrupted"], 503)
        if method == "POST" and path == "/v1/coa/prepare":
            return await self.prepare((data or {}).get("markdown"), (data or {}).get("selected_task_ids"))
        async with self.lock:
            self._load()
            if method == "POST" and path == "/v1/plans":
                data = data or {}
                request_id = identifier(data.get("request_id"))
                mission = data.get("mission")
                if not isinstance(mission, str) or not mission.strip() or len(mission) > 65536:
                    raise PlanningClientError("invalid_mission", "请输入有效任务描述")
                existing = self.by_request.get(request_id)
                if existing:
                    if self.jobs[existing]["input_hash"] != digest(mission):
                        raise PlanningClientError("idempotency_conflict", "请求 ID 已用于不同任务", 409)
                    return copy.deepcopy(self.jobs[existing])
                self._ready()
                if len(self.tasks) >= self.max_pending or len(self.jobs) >= self.max_jobs:
                    raise PlanningClientError("queue_full", "规划队列或作业存储已满", 503)
                job_id = str(uuid4())
                job = {"job_id": job_id, "request_id": request_id, "input_hash": digest(mission),
                       "mission": mission, "status": "queued", "logs": [], "result": None,
                       "error": None, "created_at": timestamp(), "updated_at": timestamp()}
                self._persist(job)
                self.jobs[job_id] = job
                self.by_request[request_id] = job_id
                task = asyncio.create_task(self._run(job))
                self.tasks[job_id] = task
                task.add_done_callback(lambda done, key=job_id: self.tasks.pop(key, None))
                return copy.deepcopy(job)
            match = re.fullmatch(r"/v1/plans/([^/]+)(/cancel)?", path)
            if not match or (method != "GET" and not (method == "POST" and match[2])):
                raise PlanningClientError("invalid_request", "不支持的规划接口")
            job_id = identifier(match[1])
            job = self.jobs.get(job_id)
            if job is None:
                self._ready()  # Sentinel readiness must not create a provider or call a model.
                raise PlanningClientError("not_found", "规划作业不存在", 404)
            if method == "POST" and job["status"] in _ACTIVE:
                self._status(job, "cancelled")
                task = self.tasks.get(job_id)
                if task:
                    task.cancel()
            return copy.deepcopy(job)

    def _ready(self):
        planner_modules()
        if self.provider_factory is None:
            resolved_provider_config(self.config_loader())

    async def _generate(self, mission):
        module = planner_modules()
        current = self.config_loader()
        preset = current.resolve_preset()
        if self.provider_factory is None:
            current, preset = resolved_provider_config(current)
            from nanobot.providers.factory import make_provider
            provider = make_provider(current, preset=preset)
        else:
            provider = self.provider_factory(current)
        model = ProviderChatModel(provider, preset)
        import yaml
        cfg_path = _PLANNER_ROOT / "config/agents.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        impl = importlib.import_module(_PACKAGE + ".core.agent_impl")
        agents = {}
        for role, cls in (("planner", impl.PlannerAgent), ("judge", impl.JudgeAgent),
                          ("reflector", impl.ReflectorAgent)):
            cfg["agents"][role].update(model_id=preset.model, use_rag=False,
                                      prompt_file=str(_PLANNER_ROOT / f"src/missionorch/prompts/{role}.txt"))
            agents[role] = cls(str(cfg_path), config=cfg, model=model)
        generation = await module.COAOrchestrator(agents=agents, config=cfg).generate(mission)
        # The standalone loop tolerates Judge/Reflector errors; embedded jobs must expose them.
        if model.failed:
            raise PlanningClientError("generation_failed", _MESSAGES["generation_failed"], 502)
        markdown = generation["coa_table"]
        try:
            prepared = await self.prepare(markdown)
        except PlanningClientError as exc:
            if (exc.code in {"invalid_references", "unparseable_plan"}
                    and isinstance(markdown, str) and markdown.strip()
                    and len(markdown.encode("utf-8")) <= self.config.max_payload_bytes):
                # An invalid original is a draft, never a validated result or revision.
                exc.failed_draft = {"markdown": markdown, "content_hash": digest(markdown),
                                    "validation": getattr(exc, "validation", {
                                        "valid": False, "errors": [{"code": exc.code, "count": 1}],
                                        "warnings": [], "scope": "structure_only"})}
            raise
        return {"markdown": markdown, "prepared": prepared, "generation": generation}

    async def _run(self, job):
        try:
            # Queue wait counts towards the total job deadline.
            async with asyncio.timeout(self.config.job_timeout_s):
                async with self.slots:
                    if job["status"] != "queued":
                        return
                    self._status(job, "running")
                    result = await self._generate(job["mission"])
                    if len(json.dumps(result, ensure_ascii=False).encode()) > self.config.max_payload_bytes * 10:
                        raise PlanningClientError("payload_too_large", "规划结果超过内容上限", 413)
                    if job["status"] == "running":
                        job["result"] = result
                        self._status(job, "completed")
        except asyncio.CancelledError:
            if job["status"] in _ACTIVE:
                self._status(job, "interrupted" if self.closed else "cancelled",
                             "interrupted" if self.closed else None)
        except TimeoutError:
            self._status(job, "timed_out", "timed_out")
        except Exception as exc:
            code = exc.code if isinstance(exc, PlanningClientError) and exc.code in _MESSAGES else "generation_failed"
            job["result"] = None
            if isinstance(exc, PlanningClientError) and getattr(exc, "failed_draft", None):
                job["failed_draft"] = exc.failed_draft
            self._status(job, "failed", code)

    async def close(self):
        self.closed = True
        tasks = list(self.tasks.values())
        for job in self.jobs.values():
            if job["status"] in _ACTIVE:
                self._status(job, "interrupted", "interrupted")
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
