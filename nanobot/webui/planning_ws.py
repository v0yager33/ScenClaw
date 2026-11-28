"""规划 RPC 位于通道边缘，交接通过现有普通 message 链路。"""
from __future__ import annotations

import asyncio
import json
from uuid import uuid4

from nanobot.config.schema import PlanningConfig
from nanobot.security.workspace_access import WorkspaceScopeError
from nanobot.webui.planning_client import PlanningClient, PlanningClientError
from nanobot.webui.planning_store import (
    PlanningStore,
    digest,
    identifier,
    revision_number,
    timestamp,
)
from nanobot.webui.scenario_options import (
    ScenarioOptionsError,
    bind_scenario_options,
    get_scenario_options,
    validate_scenario_options,
)


def _request_options(request, metadata=None):
    try:
        if "scenario_options" in request:
            return validate_scenario_options(request["scenario_options"])
        saved = get_scenario_options(metadata or {})
        return {**saved, "runtime_validate": False} if saved else None
    except ScenarioOptionsError:
        raise PlanningClientError("invalid_scenario_options", "想定生成配置无效或组合不兼容") from None


def _generation_instruction(options):
    if options is None:
        return ""
    return (
        "界面已指定想定生成模式：读取固定任务／COA原文后，必须调用 nl_to_afsim，"
        "将原文和约束完整传入 request，output_path 使用本会话产物目录。"
        "工具将强制应用本轮 generation_mode、codegen_strategy 和 runtime_validate；"
        "不得改用 afsim_generate、afsim_agent_loop 或 scenario_compile 绕过选择，"
        "也不得自行写最终源码代替该生成工具。\n"
    )


class PlanningGateway:
    def __init__(self, config: PlanningConfig, *, client=None, store=None):
        self.config = config
        self.client = client or PlanningClient(config)
        self.store = store or PlanningStore(config.max_payload_bytes)
        self.tasks: set[asyncio.Task] = set()
        self.mutations = asyncio.Lock()

    async def submit(self, channel, connection, client_id: str, envelope: dict):
        request_id = envelope.get("request_id")
        if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
            await channel._send_event(connection, "planning_response", request_id=request_id,
                                      ok=False, error={"code": "invalid_request", "message": "request_id 无效"})
            return
        if len(self.tasks) >= 8:
            await channel._send_event(connection, "planning_response", request_id=request_id,
                                      ok=False, error={"code": "busy", "message": "规划请求繁忙，请稍后重试"})
            return

        async def run():
            try:
                if not channel.is_allowed(client_id):
                    raise PlanningClientError("forbidden", "当前用户没有访问权限", 403)
                if len(json.dumps(envelope, ensure_ascii=False).encode()) > self.config.max_payload_bytes + 256 * 1024:
                    raise PlanningClientError("payload_too_large", "规划请求超过内容上限", 413)
                scope = channel._workspaces.scope_for_new_chat(
                    envelope, controls_available=channel._workspace_controls_available(connection))
                data = await self.handle(channel, connection, client_id, scope, envelope)
                await channel._send_event(connection, "planning_response", request_id=request_id, ok=True, data=data)
            except (PlanningClientError, WorkspaceScopeError) as exc:
                await channel._send_event(connection, "planning_response", request_id=request_id, ok=False,
                                          error={"code": getattr(exc, "code", "workspace_rejected"),
                                                 "message": str(exc), "status": exc.status})
            except asyncio.CancelledError:
                raise
            except Exception:
                await channel._send_event(connection, "planning_response", request_id=request_id, ok=False,
                                          error={"code": "internal_error", "message": "规划操作失败，请检查服务日志"})
        task = asyncio.create_task(run())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def handle(self, channel, connection, client_id, scope, request: dict) -> dict:
        action, root = request.get("action"), scope.project_path
        if action == "status":
            try:
                # /health 不需要鉴权，使用 prepare 之外的作业接口验证 Bearer 配置。
                await self.client.request("GET", "/v1/plans/00000000-0000-0000-0000-000000000000")
            except PlanningClientError as exc:
                if exc.status != 404:
                    return {"enabled": self.config.enabled, "available": False,
                            "poll_interval_s": self.config.poll_interval_s,
                            "error": {"code": exc.code, "message": str(exc)}}
            return {"enabled": True, "available": True, "poll_interval_s": self.config.poll_interval_s}
        if action == "list":
            plans = await asyncio.to_thread(self.store.list, root)
            return {"plans": [{key: row[key] for key in ("plan_id", "name", "task_id", "revision", "status", "created_at")}
                              | {"mission": row["mission"][:200]} for row in plans]}
        if action == "get":
            plan_id = identifier(request.get("plan_id"))
            current = await asyncio.to_thread(self.store.get, root, plan_id, request.get("revision"))
            index = current["plan"]
            if index["job_id"] and index["status"] in {"queued", "running"}:
                try:
                    job = await self.client.request("GET", f'/v1/plans/{identifier(index["job_id"])}')
                    async with self.mutations:
                        await asyncio.to_thread(self.store.update_job, root, plan_id, job)
                    current = await asyncio.to_thread(self.store.get, root, plan_id, request.get("revision"))
                except PlanningClientError as exc:
                    current["service_error"] = {"code": exc.code, "message": str(exc)}
            return current
        if action == "create":
            async with self.mutations:
                index = await asyncio.to_thread(self.store.create, root, request.get("mission"),
                                                request.get("generation_request_id"),
                                                name=request.get("name"), task_id=request.get("task_id"))
                if not index["job_id"] and not index["revision"]:
                    job = await self.client.request("POST", "/v1/plans", {
                        "request_id": index.get("job_request_id", index["request_id"]), "mission": index["mission"],
                    })
                    return await asyncio.to_thread(self.store.update_job, root, index["plan_id"], job)
                return await asyncio.to_thread(self.store.get, root, index["plan_id"])
        if action == "retry":
            async with self.mutations:
                plan_id = identifier(request.get("plan_id"))
                index = await asyncio.to_thread(self.store.begin_retry, root, plan_id,
                                                request.get("generation_request_id"))
                if not index["job_id"] and not index["revision"]:
                    job = await self.client.request("POST", "/v1/plans", {
                        "request_id": index["job_request_id"], "mission": index["mission"],
                    })
                    return await asyncio.to_thread(self.store.update_job, root, plan_id, job)
                return await asyncio.to_thread(self.store.get, root, plan_id)
        if action == "save":
            async with self.mutations:
                plan_id = identifier(request.get("plan_id"))
                await asyncio.to_thread(self.store.get, root, plan_id)
                markdown = request.get("markdown")
                if not isinstance(markdown, str):
                    raise PlanningClientError("invalid_request", "完整 Markdown 必须为文本")
                prepared = await self.client.prepare(markdown)
                return await asyncio.to_thread(self.store.save, root, plan_id,
                                                request.get("base_revision"), markdown, prepared)
        if action == "cancel":
            async with self.mutations:
                plan_id = identifier(request.get("plan_id"))
                index = (await asyncio.to_thread(self.store.get, root, plan_id))["plan"]
                if index["job_id"]:
                    job = await self.client.request("POST", f'/v1/plans/{identifier(index["job_id"])}/cancel', {})
                    return await asyncio.to_thread(self.store.update_job, root, plan_id, job)
                return await asyncio.to_thread(self.store.get, root, plan_id)
        if action == "session_scenario":
            async with self.mutations:
                return await self.session_scenario(channel, connection, client_id, scope, request)
        if action == "handoff":
            async with self.mutations:
                return await self.handoff(channel, connection, client_id, scope, request)
        raise PlanningClientError("invalid_action", "不支持的规划操作")

    async def session_scenario(self, channel, connection, client_id, scope, request):
        """Dispatch once into a saved session; dispatch is not generation success."""
        import re
        from copy import copy
        from pathlib import Path

        from nanobot.security.workspace_access import validate_workspace_scope_payload
        from nanobot.session.webui_turns import websocket_turn_wall_started_at
        from nanobot.webui.session_artifacts import (
            _binding,
            _regular_file,
            _safe_path,
            ensure_session_artifacts,
        )

        if not channel.is_allowed(client_id):
            raise PlanningClientError("forbidden", "当前用户没有访问权限", 403)
        key = request.get("session_key")
        if not isinstance(key, str) or re.fullmatch(r"websocket:[A-Za-z0-9_:-]{1,64}", key) is None:
            raise PlanningClientError("invalid_request", "必须指定已有 WebSocket 会话")
        raw_id = request.get("generation_request_id")
        if not isinstance(raw_id, str):
            raise PlanningClientError("invalid_id", "生成请求 ID 必须为 UUID")
        generation_id = identifier(raw_id)
        chat_id = key.split(":", 1)[1]
        sessions = channel.gateway.session_manager
        if sessions is None:
            raise PlanningClientError("session_unavailable", "会话存储不可用", 503)
        path = sessions._get_session_path(key)
        if not path.is_file():
            raise PlanningClientError("not_found", "会话不存在，不会自动创建", 404)
        # Validate durable scope before loading history; never fall back to the RPC root.
        try:
            with path.open(encoding="utf-8") as stream:
                header = json.loads(stream.readline())
            metadata = header["metadata"]
            saved_scope = metadata["workspace_scope"]
            if (header.get("_type") != "metadata" or header.get("key") != key
                    or not isinstance(saved_scope, dict)
                    or not isinstance(saved_scope.get("project_path"), str)
                    or not Path(saved_scope["project_path"]).is_absolute()
                    or saved_scope.get("access_mode") not in {"restricted", "full"}):
                raise ValueError("invalid saved scope")
            bound_scope = validate_workspace_scope_payload(
                saved_scope, default_workspace=scope.project_path,
                default_restrict_to_workspace=scope.restrict_to_workspace,
                source_channel="websocket")
        except (OSError, ValueError, KeyError, TypeError):
            raise PlanningClientError("workspace_rejected", "会话缺少合法的已保存工作区范围", 403) from None
        if bound_scope.metadata() != scope.metadata():
            raise PlanningClientError("workspace_rejected", "请求工作区或访问模式与会话不一致", 403)
        artifacts, source = _binding(key, metadata)
        if artifacts is None:
            raise PlanningClientError("legacy_session", "旧会话未绑定任务产物，不能一键生成想定", 409)
        if source is not None:
            identifier(source.get("plan_id"))
            revision_number(source.get("revision"))
        session = sessions._cache.get(key) or sessions._load(key)
        if session is None:
            raise PlanningClientError("not_found", "会话不存在", 404)
        if (session.key != key or session.metadata.get("workspace_scope") != saved_scope
                or session.metadata.get("session_artifacts") != artifacts
                or session.metadata.get("planning_source") != source):
            raise PlanningClientError("binding_conflict", "会话绑定已变化，请重新读取", 409)
        sessions._cache[key] = session

        options = _request_options(request, session.metadata)
        records = session.metadata.get("scenario_generations", [])
        # Never evict IDs: doing so would permit an old request to be dispatched again.
        if not isinstance(records, list) or len(records) > 64:
            raise PlanningClientError("generation_conflict", "生成记录无效", 409)
        seen = set()
        for item in records:
            if (not isinstance(item, dict)
                    or set(item) not in ({"generation_request_id", "status", "created_at"},
                                         {"generation_request_id", "status", "created_at", "scenario_options"})
                    or not isinstance(item.get("generation_request_id"), str)
                    or identifier(item["generation_request_id"]) != item["generation_request_id"]
                    or item["generation_request_id"] in seen
                    or item.get("status") not in {"dispatched", "interrupted"}
                    or not isinstance(item.get("created_at"), str)):
                raise PlanningClientError("generation_conflict", "生成记录无效", 409)
            seen.add(item["generation_request_id"])
        result = {"session_key": key, "output_dir": artifacts["output_dir"],
                  "status": "interrupted", "generation_request_id": generation_id}
        previous = next((item for item in records if item["generation_request_id"] == generation_id), None)
        if previous is not None:
            if previous.get("scenario_options") != options:
                raise PlanningClientError("idempotency_conflict", "生成请求 ID 已绑定其他生成配置", 409)
            return {**result, "status": previous["status"]}
        pending = getattr(getattr(channel.bus, "inbound", None), "_queue", ())
        if (websocket_turn_wall_started_at(chat_id) is not None
                or session.metadata.get("pending_user_turn")
                or any(msg.channel == "websocket" and msg.chat_id == chat_id for msg in pending)):
            raise PlanningClientError("busy", "本会话已有活跃或待执行轮次", 409)
        if len(records) >= 64:
            raise PlanningClientError("generation_limit", "本会话生成请求数量已达上限", 409)
        if source is not None:
            coa = _safe_path(bound_scope.project_path, source["coa_path"])
            if not _regular_file(coa):
                raise PlanningClientError("not_found", "冻结 COA 快照不存在", 404)
            if digest(coa.read_text(encoding="utf-8")) != source.get("snapshot_hash"):
                raise PlanningClientError("content_mismatch", "冻结 COA 快照校验失败", 409)
        # The binding must already exist; ensure may restore placeholders, never rebind.
        ensure_session_artifacts(session, bound_scope.project_path)
        folder = artifacts["output_dir"]
        basis = (f'工作区相对路径 {source["coa_path"]} 中的固定 COA 快照，严格保持冻结执行范围，'
                 "不恢复未选行动，不读取规划区最新稿"
                 if source is not None else
                 f'本会话的任务草稿（工作区相对路径 {artifacts["task_path"]}）和本会话已有对话')
        content = (
            f"请依据{basis}生成 AFSIM 想定，使用 afsim-scenario 工具链。\n"
            f"{_generation_instruction(options)}"
            "先读取同目录已有产物；任务信息不足时在本会话询问，不自行补造关键参数。\n"
            f"想定与当前结构数据只保存到 {folder}/ 内，在同一目录更新并保留错误／反馈历史。"
            "不覆盖 coa.md 或 source.json，不另开会话。占位文件、消息派发与结构检查"
            "均不代表想定生成成功或通过真实仿真验证。"
        )
        record = {"generation_request_id": generation_id, "status": "interrupted",
                  "created_at": timestamp()}
        if options is not None:
            record["scenario_options"] = options
            bind_scenario_options({}, session.metadata, scenario_options=options)
        session.metadata["scenario_generations"] = [*records, record]
        # Persist uncertainty before publication. A crash/cancellation must never replay it.
        sessions.save(session, fsync=True)

        def mark(status):
            current = sessions._cache.get(key) or session
            current_records = current.metadata.get("scenario_generations", [])
            if (not path.is_file() or not isinstance(current_records, list)
                    or current.metadata.get("workspace_scope") != saved_scope
                    or current.metadata.get("session_artifacts") != artifacts
                    or current.metadata.get("planning_source") != source):
                return
            target = next((item for item in current_records if isinstance(item, dict)
                           and item.get("generation_request_id") == generation_id), None)
            if target is None:
                return  # A late result cannot replace another request's record.
            target["status"] = status
            try:
                sessions.save(current, fsync=True)
            except OSError:
                if status != "interrupted":
                    raise
                # The pre-publication durable record is already interrupted.
            result["status"] = status

        # Reuse the ordinary message handler with shared services/bus, but suppress
        # its auto-subscription locally. Never mutate the live channel's attach state.
        dispatch_channel = copy(channel)
        dispatch_channel._attach = lambda *_args: None

        async def no_hydration(_chat_id):
            return None

        dispatch_channel._hydrate_after_subscribe = no_hydration
        try:
            published = await dispatch_channel._dispatch_envelope(connection, client_id, {
                "type": "message", "chat_id": chat_id, "content": content,
                "webui": True, "turn_id": generation_id,
                "workspace_scope": bound_scope.metadata(),
                **({"scenario_options": options} if options is not None else {}),
            })
            if published is True:
                mark("dispatched")
        except asyncio.CancelledError:
            mark("interrupted")
            raise
        except Exception:
            mark("interrupted")
        await channel._send_event(connection, "session_updated", chat_id=chat_id, scope="messages")
        return result

    async def handoff(self, channel, connection, client_id, scope, request):
        root = scope.project_path
        plan_id = identifier(request.get("plan_id"))
        revision = revision_number(request.get("revision"))
        current = await asyncio.to_thread(self.store.get, root, plan_id, revision)
        document = current["document"]
        if request.get("content_hash") != document["content_hash"]:
            raise PlanningClientError("version_conflict", "交接版本内容已变化，请重新选择", 409)
        selection = request.get("selected_task_ids")
        if selection is not None and (not isinstance(selection, list) or any(not isinstance(item, str) for item in selection)):
            raise PlanningClientError("invalid_selection", "选择必须为行动 ID 数组")
        ids = [task["id"] for task in document["tasks"]]
        if selection is not None and (not selection or len(set(selection)) != len(selection) or not set(selection).issubset(ids)):
            raise PlanningClientError("invalid_selection", "请选择有效且不重复的行动")
        selected = None if selection is None else [item for item in ids if item in selection]
        options = _request_options(request)
        binding = {"plan_id": plan_id, "revision": revision, "content_hash": document["content_hash"],
                   "selected_task_ids": selected}
        if options is not None:
            binding["scenario_options"] = options
        handoff_id = None if request.get("preview") is True else identifier(request.get("handoff_id"))
        if handoff_id:
            existing = await asyncio.to_thread(self.store.handoff_existing, root, handoff_id)
            if existing:
                if (any(existing.get(key) != value for key, value in binding.items())
                        or existing.get("scenario_options") != options):
                    raise PlanningClientError("idempotency_conflict", "交接 ID 已绑定其他选择", 409)
                snapshot_path = self.store.path(root, existing["coa_path"])
                if not snapshot_path.is_file() or digest(await asyncio.to_thread(snapshot_path.read_text, encoding="utf-8")) != existing["snapshot_hash"]:
                    raise PlanningClientError("content_mismatch", "交接快照已变化，无法复用", 409)
                self.ensure_session(channel, existing, scope)
                if existing["status"] != "dispatched":
                    existing = await asyncio.to_thread(self.store.mark_handoff, root, existing, "interrupted")
                return existing
        prepared = await self.client.prepare(document["markdown"], selected)
        self.store._check_prepared(document["markdown"], prepared)
        snapshot = prepared["snapshot_markdown"]
        expected = ids if selected is None else selected
        if prepared.get("selected_task_ids") != expected or prepared["tasks"] != document["tasks"]:
            raise PlanningClientError("content_mismatch", "远端选择与当前版本行动索引不一致", 502)
        if digest(snapshot) != prepared["snapshot_hash"]:
            raise PlanningClientError("content_mismatch", "选择快照校验失败", 502)
        if not handoff_id:
            return {"snapshot_markdown": snapshot, "snapshot_hash": prepared["snapshot_hash"],
                    "selection_note": prepared["selection_note"], "selected_task_ids": prepared["selected_task_ids"]}
        sessions = channel.gateway.session_manager
        if sessions is None:
            raise PlanningClientError("session_unavailable", "会话存储不可用，无法交接", 503)
        chat_id = str(uuid4())
        folder = f"scenarios/{handoff_id}"
        source = {**binding, "name": current["plan"]["name"], "task_id": current["plan"]["task_id"],
                  "handoff_id": handoff_id, "chat_id": chat_id,
                  "snapshot_hash": prepared["snapshot_hash"], "coa_path": f"{folder}/coa.md",
                  "output_dir": folder, "created_at": timestamp(), "status": "interrupted"}
        await asyncio.to_thread(self.store.create_handoff, root, source, snapshot)
        self.ensure_session(channel, source, scope)
        content = (
            f"请依据工作区相对路径 {folder}/coa.md 中的固定 COA 快照生成 AFSIM 想定。\n"
            "这是固定 COA 执行范围；使用 afsim-scenario 工具链及界面选择的生成模式，"
            "严格遵守快照执行范围，不恢复未选行动。缺少必要参数请在本会话询问。\n"
            f"{_generation_instruction(options)}"
            f"将想定与当前结构数据保存到 {folder}/ 内。后续修改先读取该目录的当前产物，"
            "在同一目录更新并保留错误／反馈历史，不覆盖 coa.md 或 source.json，"
            "不读取规划区最新稿，不另开会话。结构检查不代表已通过真实仿真。"
        )
        source = await asyncio.to_thread(self.store.mark_handoff, root, source, "dispatching")
        from copy import copy
        dispatch_channel = copy(channel)
        dispatch_channel._attach = lambda *_args: None

        async def no_hydration(_chat_id):
            return None

        dispatch_channel._hydrate_after_subscribe = no_hydration
        try:
            published = await dispatch_channel._dispatch_envelope(connection, client_id, {
                "type": "message", "chat_id": chat_id, "content": content,
                "webui": True, "turn_id": handoff_id, "workspace_scope": scope.metadata(),
                **({"scenario_options": options} if options is not None else {}),
            })
            if published is not True:
                raise PlanningClientError("dispatch_interrupted", "交接发布未确认，请打开已有会话检查", 503)
            source = await asyncio.to_thread(self.store.mark_handoff, root, source, "dispatched")
        except asyncio.CancelledError:
            await asyncio.to_thread(self.store.mark_handoff, root, source, "interrupted")
            raise
        except Exception:
            # 已创建来源与会话，返回引用供用户检查；不自动重放可能已发布的首轮。
            source = await asyncio.to_thread(self.store.mark_handoff, root, source, "interrupted")
        await channel._send_event(connection, "session_updated", chat_id=chat_id, scope="messages")
        return source

    def ensure_session(self, channel, source, scope):
        """恢复派发前中断的空会话；从不重放首轮。"""
        sessions = channel.gateway.session_manager
        if sessions is None:
            raise PlanningClientError("session_unavailable", "会话存储不可用，无法交接", 503)
        chat_id = identifier(source["chat_id"])
        channel._workspaces.persist_scope(chat_id, scope)
        session = sessions.get_or_create(f"websocket:{chat_id}")
        session.metadata["planning_source"] = {key: source[key] for key in (
            "plan_id", "revision", "handoff_id", "content_hash", "snapshot_hash", "coa_path", "output_dir")}
        from nanobot.webui.planning_store import planning_identity
        from nanobot.webui.session_artifacts import ensure_session_artifacts

        identity = planning_identity(source)
        session.metadata["planning_source"].update(identity)
        if not session.metadata.get("title"):
            session.metadata["title"] = identity["name"]

        if "scenario_options" in source:
            bind_scenario_options({}, session.metadata, scenario_options=_request_options(source))
        ensure_session_artifacts(session, scope.project_path)
        sessions.save(session)

    async def close(self):
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        close = getattr(self.client, "close", None)
        if close is not None:
            await close()
