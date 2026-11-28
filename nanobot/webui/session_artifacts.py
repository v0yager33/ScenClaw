"""Session-owned draft artifacts and offline, session-bound planning history."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path, PurePosixPath
from typing import Any

from nanobot.webui.planning_client import PlanningClientError
from nanobot.webui.planning_store import PlanningStore, identifier, revision_number
from nanobot.webui.scenario_options import ScenarioOptionsError, get_scenario_options

MAX_SCENARIO_FILES = 64
MAX_SCENARIO_DEPTH = 3
MAX_SCAN_ENTRIES = 512
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_SCENARIO_BYTES = 16 * 1024 * 1024
MAX_HISTORY_VERSIONS = 256


def _rejected(message: str = "会话产物路径无效") -> PlanningClientError:
    return PlanningClientError("path_rejected", message, 403)


def _is_link(path: Path) -> bool:
    # Junctions are directory links on Windows, even when is_symlink() is false.
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def _relative(value: Any) -> str:
    if (not isinstance(value, str) or not value or "\\" in value
            or ":" in value or "\x00" in value):
        raise _rejected()
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {".", "..", ""} for part in value.split("/")):
        raise _rejected()
    return path.as_posix()


class _ReadOnlyPlanningStore(PlanningStore):
    """get() may recover an orphan revision; retain its index only in memory."""

    def _write(self, root, relative, data, *, immutable=False):
        # Only get() is used by the HTTP reader. Never persist a recovered index.
        return None

    def path(self, root: Path, relative: str) -> Path:
        path = super().path(root, _relative(relative))
        cursor = path
        root = root.resolve(strict=True)
        while cursor != root:
            if _is_link(cursor):
                raise _rejected("会话产物或规划路径不允许符号链接")
            cursor = cursor.parent
        return path


def _safe_path(root: Path, relative: str) -> Path:
    return _ReadOnlyPlanningStore().path(root, relative)


def _regular_file(path: Path, *, max_bytes: int | None = MAX_FILE_BYTES) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if _is_link(path) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise _rejected("会话产物必须为非链接的普通文件")
    if max_bytes is not None and info.st_size > max_bytes:
        raise PlanningClientError("payload_too_large", "会话产物文件超过上限", 413)
    return True


def _output_dir(session_key: str, source: dict | None) -> str:
    if source is not None:
        expected = f'scenarios/{identifier(source.get("handoff_id"))}'
        if (_relative(source.get("output_dir")) != expected
                or _relative(source.get("coa_path")) != f"{expected}/coa.md"):
            raise _rejected("交接目录与冻结快照绑定不一致")
        return expected
    return f'scenarios/sessions/{identifier(session_key.removeprefix("websocket:"))}'


def _binding(session_key: str, metadata: dict) -> tuple[dict | None, dict | None]:
    source = metadata.get("planning_source")
    artifacts = metadata.get("session_artifacts")
    if source is not None and not isinstance(source, dict):
        raise _rejected("规划绑定无效")
    if artifacts is not None:
        if not isinstance(artifacts, dict) or artifacts.get("schema_version") != 1:
            raise _rejected("会话产物绑定无效")
        expected = _output_dir(session_key, source)
        if (_relative(artifacts.get("output_dir")) != expected
                or _relative(artifacts.get("task_path")) != f"{expected}/task.md"):
            raise _rejected("会话产物目录与会话绑定不一致")
    return artifacts, source


def _create_draft(root: Path, relative: str, text: str) -> None:
    path = _safe_path(root, relative)
    if _regular_file(path, max_bytes=None):
        return
    # Exclusive creation protects edits and interrupted/repeated handoffs.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o666)
    except FileExistsError:
        _regular_file(_safe_path(root, relative), max_bytes=None)
        return
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def ensure_session_artifacts(session, root: Path) -> dict:
    """Called only at real new_chat / handoff creation, never by a GET."""
    artifacts, source = _binding(session.key, session.metadata)
    folder = _output_dir(session.key, source)
    directory = _safe_path(root, folder)
    directory.mkdir(parents=True, exist_ok=True)
    _safe_path(root, folder)
    task = "# 任务草稿\n\n尚未填写任务，请在本会话中明确目标、实体、约束和验收条件。\n"
    if source is not None:
        coa_path = _safe_path(root, source["coa_path"])
        if not _regular_file(coa_path):
            raise PlanningClientError("not_found", "冻结 COA 快照不存在", 404)
        task = (
            "# 任务草稿\n\n本草稿引用交接时已冻结的 COA，不代表想定已生成或已验证。\n\n"
            f'冻结快照（工作区相对路径）：[{source["coa_path"]}](coa.md)\n'
            f'来源规划：{identifier(source.get("plan_id"))}；'
            f'绑定版本：{revision_number(source.get("revision"))}。\n'
            "任务范围以该快照为准；本文件不是规划区最新稿的副本。\n"
        )
    _create_draft(root, f"{folder}/task.md", task)
    _create_draft(root, f"{folder}/scenario.txt", (
        "# 想定待生成：本文件仅为占位注释，不含已生成的 AFSIM 想定。\n"
        "# 尚未进行结构校验或真实仿真验证。\n"
    ))
    if artifacts is None:
        artifacts = {"schema_version": 1, "task_path": f"{folder}/task.md", "output_dir": folder}
        session.metadata["session_artifacts"] = artifacts
    return artifacts


def session_artifact_runtime_lines(session_key: str, metadata: dict, root: Path) -> list[str]:
    """Expose validated path/preferences metadata, never file or instruction contents."""
    lines: list[str] = []
    try:
        options = get_scenario_options(metadata)
        if options is not None:
            lines.append(
                "Scenario generation options (metadata only; scenario generation must call "
                "nl_to_afsim, not legacy afsim_generate/afsim_agent_loop/scenario_compile or "
                "manual final-source writes; use these generation_mode/runtime_validate values "
                "and codegen_strategy only for llm_direct; "
                "non-react requires single_file_noncombat; not a verification result): "
                + json.dumps(options, ensure_ascii=False, sort_keys=True)
            )
    except ScenarioOptionsError:
        pass  # Never expose malformed preferences, arbitrary fields or instruction text.
    try:
        artifacts, source = _binding(session_key, metadata)
        if artifacts is None:
            return lines
        folder = artifacts["output_dir"]
        if not _safe_path(root, folder).is_dir():
            return lines
        task_path = _safe_path(root, artifacts["task_path"])
        if not _regular_file(task_path):
            return lines
        info = {"output_dir": folder, "task_path": artifacts["task_path"],
                "scenario_path": f"{folder}/scenario.txt",
                "verification_status": "not_inferred_from_file_existence"}
        if source is not None:
            info.update(plan_id=identifier(source.get("plan_id")),
                        revision=revision_number(source.get("revision")),
                        frozen_coa_path=source["coa_path"])
        lines.append("Session artifacts (workspace-relative paths, metadata only): "
                     + json.dumps(info, ensure_ascii=False, sort_keys=True))
        return lines
    except (PlanningClientError, OSError, ValueError):
        return lines  # Invalid/stale bindings must never leak an unvalidated path.


def _scenario_paths(root: Path, folder: str) -> list[str]:
    directory = _safe_path(root, folder)
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise _rejected("会话产物目录不是目录")
    paths: list[str] = []
    modified: dict[str, int] = {}
    scanned = total_bytes = 0
    pending = [(directory, 0)]
    while pending and scanned < MAX_SCAN_ENTRIES and len(paths) < MAX_SCENARIO_FILES:
        current, depth = pending.pop()
        _safe_path(root, current.relative_to(root.resolve(strict=True)).as_posix())
        with os.scandir(current) as entries:
            for entry in entries:
                scanned += 1
                if scanned > MAX_SCAN_ENTRIES or len(paths) >= MAX_SCENARIO_FILES:
                    break
                candidate = Path(entry.path)
                if entry.name.startswith(".") or _is_link(candidate):
                    continue
                relative = candidate.relative_to(root.resolve(strict=True)).as_posix()
                try:
                    candidate = _safe_path(root, relative)
                    if entry.is_dir(follow_symlinks=False):
                        if depth < MAX_SCENARIO_DEPTH:
                            pending.append((candidate, depth + 1))
                        continue
                    # Whitelist actual scenario files; source.json / coa.md are never exposed.
                    if (candidate.suffix.lower() not in {".txt", ".afsim"}
                            or not _regular_file(candidate, max_bytes=MAX_FILE_BYTES)):
                        continue
                    size = candidate.stat().st_size
                    if total_bytes + size > MAX_SCENARIO_BYTES:
                        continue
                except PlanningClientError:
                    continue  # Unsafe/oversized discovered files are omitted, not followed.
                paths.append(relative)
                modified[relative] = candidate.stat().st_mtime_ns
                total_bytes += size
    # Prefer recent entry files over the initial draft; recency is not validation.
    return sorted(paths, key=lambda path: (Path(path).name not in {"main.txt", "scenario.txt"},
                                          -modified[path], path))


def _planning_payload(root: Path, source: dict, revision: int | None) -> dict:
    plan_id = identifier(source.get("plan_id"))
    bound = revision_number(source.get("revision"))
    selected = bound if revision is None else revision_number(revision)
    store = _ReadOnlyPlanningStore()
    current = store.get(root, plan_id, selected)
    index = current["plan"]
    latest = index["revision"]
    if bound > latest:
        raise PlanningClientError("not_found", "绑定的规划版本不存在", 404)
    if latest > MAX_HISTORY_VERSIONS:
        raise PlanningClientError("payload_too_large", "规划历史版本数量超过上限", 413)
    versions = []
    for number in range(1, latest + 1):
        document = (current["document"] if number == selected
                    else store.get(root, plan_id, number)["document"])
        versions.append({key: document[key] for key in ("revision", "created_at", "content_hash")})
    return {"plan_id": plan_id, "name": index["name"], "task_id": index["task_id"],
            "bound_revision": bound, "latest_revision": latest,
            "mission": index["mission"], "versions": versions, "document": current["document"]}


def session_artifacts_payload(session_key: str, metadata: dict, root: Path,
                              revision: int | None = None) -> dict:
    """Read only the explicitly bound directory and plan; never search a workspace."""
    artifacts, source = _binding(session_key, metadata)
    payload = {"schema_version": 1, "session_key": session_key, "empty": artifacts is None,
               "task_path": None, "output_dir": None, "scenario_paths": [], "planning": None}
    if artifacts is not None:
        folder = artifacts["output_dir"]
        task_path = _safe_path(root, artifacts["task_path"])
        payload.update(output_dir=folder, scenario_paths=_scenario_paths(root, folder))
        if _regular_file(task_path):
            payload["task_path"] = artifacts["task_path"]
    if source is not None:
        payload["planning"] = _planning_payload(root, source, revision)
    elif revision is not None:
        raise PlanningClientError("not_found", "本会话未绑定规划", 404)
    from nanobot.webui.scenario_options import ScenarioOptionsError, get_scenario_options
    try:
        options = get_scenario_options(metadata)
        if options is not None:
            payload["scenario_options"] = {**options, "runtime_validate": False}
    except ScenarioOptionsError:
        pass  # Invalid saved preferences never leak through read-only artifacts.
    return payload
