"""Regressions for dispatch ownership, continuation and checkpoint replay."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from nanobot.agent.cron_turns import CronTurnCoordinator
from nanobot.agent.loop import AgentLoop, TurnContext, TurnState
from nanobot.agent.runner import _MAX_INJECTION_CYCLES
from nanobot.bus.events import InboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.cron.session_turns import CRON_TRIGGER_META
from nanobot.providers.base import LLMResponse, ToolCallRequest
from nanobot.providers.factory import ProviderSnapshot
from nanobot.session.goal_state import GOAL_STATE_KEY
from nanobot.session.manager import SessionManager
from nanobot.session.turn_continuation import (
    INTERNAL_CONTINUATION_PENDING_META,
    internal_continuation_inbound,
    maybe_continue_turn,
)


@pytest.fixture
def loop_factory(tmp_path, monkeypatch):
    # Keep these regressions independent of changing provider mock interfaces.
    monkeypatch.setenv("NANOBOT_MAX_CONCURRENT_REQUESTS", "3")

    def factory():
        provider = MagicMock()
        provider.get_default_model.return_value = "test-model"
        provider.generation = SimpleNamespace(
            max_tokens=4096, temperature=0.1, reasoning_effort=None,
        )
        provider.estimate_prompt_tokens.return_value = (10_000, "test")
        return AgentLoop(
            bus=MessageBus(), provider=provider, workspace=tmp_path, model="test-model",
        )

    return factory


def _message(content="start", *, metadata=None):
    return InboundMessage(
        channel="test", sender_id="user", chat_id="regression",
        content=content, metadata=metadata or {},
    )


def _quiet_loop(loop_factory, monkeypatch):
    loop = loop_factory()
    loop.context_compaction = False
    monkeypatch.setattr(loop.consolidator, "maybe_consolidate_by_tokens", AsyncMock())
    monkeypatch.setattr(loop, "_build_bus_progress_callback", AsyncMock(return_value=None))
    monkeypatch.setattr(loop, "_build_retry_wait_callback", AsyncMock(return_value=None))
    monkeypatch.setattr(loop.tools, "get_definitions", MagicMock(return_value=[]))
    monkeypatch.setattr(loop.tools, "execute", AsyncMock(return_value="tool succeeded"))
    monkeypatch.setattr(loop.tools, "prepare_call", lambda name, args: (None, args, None))

    def build(msg, session, history, pending_summary, **kwargs):
        return [
            {"role": "system", "content": "Test assistant."},
            *deepcopy(history),
            {"role": "user", "content": msg.content},
        ]

    monkeypatch.setattr(loop, "_build_initial_messages", build)
    return loop


@pytest.mark.asyncio
async def test_inflight_two_requests_keep_provider_model_pair(loop_factory, monkeypatch):
    loop = _quiet_loop(loop_factory, monkeypatch)
    old_provider = loop.provider
    old_runner = loop.runner
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def old_chat(*, model, **kwargs):
        calls.append(("old", model))
        if len(calls) == 1:
            entered.set()
            await release.wait()
            return LLMResponse(content="read", tool_calls=[
                ToolCallRequest(id="old-call", name="read_file", arguments={"path": "x"}),
            ])
        return LLMResponse(content="old completed")

    new_provider = MagicMock()
    new_provider.generation = old_provider.generation
    new_provider.estimate_prompt_tokens.return_value = (10, "test")

    async def new_chat(*, model, **kwargs):
        calls.append(("new", model))
        return LLMResponse(content="new completed")

    old_provider.chat_with_retry = old_chat
    new_provider.chat_with_retry = new_chat
    task = asyncio.create_task(loop._run_agent_loop([
        {"role": "user", "content": "old turn"},
    ]))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        loop._apply_provider_snapshot(ProviderSnapshot(
            provider=new_provider, model="new-model",
            context_window_tokens=128_000, signature=("new",),
        ))
        assert loop.runner is not old_runner
        assert old_runner.provider is old_provider
        result = await loop._run_agent_loop([{"role": "user", "content": "new turn"}])
        assert result[0] == "new completed"
        release.set()
        assert (await asyncio.wait_for(task, 2))[0] == "old completed"
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert calls == [
        ("old", "test-model"), ("new", "new-model"), ("old", "test-model"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting_on", ["gate", "lock"])
async def test_queued_cron_cancel_terminates_real_coordinator(
    loop_factory, monkeypatch, waiting_on,
):
    loop = _quiet_loop(loop_factory, monkeypatch)
    loop._running = True
    assert isinstance(loop._cron_turns, CronTurnCoordinator)
    entered = asyncio.Event()

    class ObservedSemaphore(asyncio.Semaphore):
        async def acquire(self):
            entered.set()
            return await super().acquire()

    class ObservedLock(asyncio.Lock):
        async def acquire(self):
            entered.set()
            return await super().acquire()

    msg = _message(metadata={CRON_TRIGGER_META: {"job_id": "job", "run_id": "run"}})
    active_pending = asyncio.Queue(maxsize=20)
    if waiting_on == "gate":
        held = ObservedSemaphore(1)
        loop._concurrency_gate = held
    else:
        held = ObservedLock()
        loop._session_locks[msg.session_key] = held
        loop._pending_queues[msg.session_key] = active_pending
    await held.acquire()
    entered.clear()
    deferred = _message("next cron")
    loop._cron_turns.defer(msg.session_key, deferred)
    complete = MagicMock(wraps=loop._cron_turns.complete)
    monkeypatch.setattr(loop._cron_turns, "complete", complete)
    publisher = SimpleNamespace(run_status_changed=AsyncMock(), clear_turn=MagicMock())
    monkeypatch.setattr(loop, "_runtime_events", lambda: publisher)

    submit = asyncio.create_task(loop.submit_cron_turn(msg))
    dispatch = None
    try:
        queued = await asyncio.wait_for(loop.bus.consume_inbound(), 2)
        dispatch = asyncio.create_task(loop._dispatch(queued))
        await asyncio.wait_for(entered.wait(), 2)
        dispatch.cancel("queued-cancel")
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await asyncio.wait_for(dispatch, 2)
        with pytest.raises(asyncio.CancelledError) as waiter_cancelled:
            await asyncio.wait_for(asyncio.shield(submit), 2)
        assert cancelled.value.args == waiter_cancelled.value.args == ("queued-cancel",)
        assert complete.call_count == 1
        assert complete.call_args.kwargs["error"] is cancelled.value
        assert loop._cron_turns._waiters == {}
        assert loop._cron_turns._pending_messages_by_run_id == {}
        assert loop._cron_turns.deferred_queues == {}
        assert await loop.bus.consume_inbound() is deferred
        if waiting_on == "lock":
            assert loop._pending_queues[msg.session_key] is active_pending
        else:
            assert loop._pending_queues == {}
            assert not loop._session_locks[msg.session_key].locked()
        # A cancelled queued turn never owned the active turn's runtime.
        publisher.run_status_changed.assert_not_awaited()
        publisher.clear_turn.assert_not_called()
    finally:
        held.release()
        submit.cancel()
        if dispatch is not None:
            dispatch.cancel()
        await asyncio.gather(submit, *([dispatch] if dispatch else []), return_exceptions=True)


@pytest.mark.asyncio
async def test_cron_gate_error_completes_once_and_propagates(loop_factory, monkeypatch):
    loop = _quiet_loop(loop_factory, monkeypatch)
    loop._running = True
    error = RuntimeError("gate failed")

    class FailedGate:
        async def __aenter__(self):
            raise error

        async def __aexit__(self, *args):
            return False

    loop._concurrency_gate = FailedGate()
    complete = MagicMock(wraps=loop._cron_turns.complete)
    monkeypatch.setattr(loop._cron_turns, "complete", complete)
    msg = _message(metadata={CRON_TRIGGER_META: {"job_id": "job", "run_id": "run"}})
    submit = asyncio.create_task(loop.submit_cron_turn(msg))
    queued = await asyncio.wait_for(loop.bus.consume_inbound(), 2)
    with pytest.raises(RuntimeError) as caught:
        await loop._dispatch(queued)
    with pytest.raises(RuntimeError) as waiter:
        await asyncio.wait_for(submit, 2)
    assert caught.value is waiter.value is error
    assert complete.call_count == 1
    assert loop._pending_queues == {}
    assert loop._cron_turns._waiters == {}
    assert not loop._session_locks[msg.session_key].locked()


@pytest.mark.asyncio
@pytest.mark.parametrize("bus_maxsize", [0, 1])
async def test_five_injection_cycles_and_full_queue_continue_without_user_trigger(
    loop_factory, monkeypatch, bus_maxsize,
):
    loop = _quiet_loop(loop_factory, monkeypatch)
    assert _MAX_INJECTION_CYCLES == 5
    loop.max_iterations = 6
    loop.bus.inbound = asyncio.Queue(maxsize=bus_maxsize)
    msg = _message()
    session = loop.sessions.get_or_create(msg.session_key)
    session.metadata[GOAL_STATE_KEY] = {"status": "active", "objective": "Finish work."}
    late_messages = [_message(f"late-user-{i:02}") for i in range(20)]
    calls = 0
    contexts = []
    original_save = loop._state_save
    saved = asyncio.Event()
    continuation_ran = asyncio.Event()
    original_restore = loop._state_restore

    async def restore(ctx):
        if internal_continuation_inbound(ctx.msg.metadata):
            continuation_ran.set()
        return await original_restore(ctx)

    async def save(ctx):
        contexts.append(ctx)
        result = await original_save(ctx)
        if len(contexts) == 1:
            assert calls == 6
            assert ctx.deferred_continuation is not None
            assert ctx.session.metadata["_sustained_goal_continuation_rounds"] == 1
            saved.set()
        return result

    async def chat(**kwargs):
        nonlocal calls
        calls += 1
        if calls <= 5:
            loop._pending_queues[msg.session_key].put_nowait(_message(f"injected-user-{calls}"))
            return LLMResponse(content=f"intermediate-{calls}")
        if calls == 6:
            queue = loop._pending_queues[msg.session_key]
            assert queue.empty()
            for item in late_messages:
                queue.put_nowait(item)
            return LLMResponse(content="one more tool", tool_calls=[
                ToolCallRequest(id="sixth-call", name="read_file", arguments={"path": "x"}),
            ])
        session.metadata[GOAL_STATE_KEY]["status"] = "completed"
        return LLMResponse(content="completed")

    loop.provider.chat_with_retry = chat
    monkeypatch.setattr(loop, "_state_restore", restore)
    monkeypatch.setattr(loop, "_state_save", save)
    original_publish = loop.bus.publish_inbound
    published = []

    async def publish(item):
        assert saved.is_set(), "Continuation/leftovers escaped before durable save"
        assert msg.session_key not in loop._pending_queues
        assert not loop._session_locks[msg.session_key].locked()
        assert loop._concurrency_gate._value == 3
        durable = SessionManager(loop.workspace).get_or_create(msg.session_key)
        assert loop._RUNTIME_CHECKPOINT_KEY not in durable.metadata
        assert any(m.get("tool_call_id") == "sixth-call" for m in durable.messages)
        published.append(item)
        await original_publish(item)

    monkeypatch.setattr(loop.bus, "publish_inbound", publish)
    dispatch = asyncio.create_task(loop._dispatch(msg))

    async def automatic_next_turns():
        inbound = [await loop.bus.consume_inbound() for _ in range(21)]
        await dispatch
        for item in inbound:
            await loop._dispatch(item)

    worker = asyncio.create_task(automatic_next_turns())
    try:
        await asyncio.wait_for(asyncio.shield(dispatch), 3)
        assert contexts[0].deferred_continuation is None
        await asyncio.wait_for(worker, 5)
    finally:
        dispatch.cancel()
        worker.cancel()
        await asyncio.gather(dispatch, worker, return_exceptions=True)
        await loop.close_mcp()

    assert published[:20] == late_messages
    assert len(published) == 21
    assert internal_continuation_inbound(published[-1].metadata)
    assert continuation_ran.is_set()
    assert calls == 27
    assert contexts[0].suppress_response
    user_content = "\n".join(
        str(m.get("content", "")) for m in session.messages if m.get("role") == "user"
    )
    for i in range(1, 6):
        assert user_content.count(f"injected-user-{i}") == 1
    for item in late_messages:
        assert user_content.count(item.content) == 1
    assert loop._pending_queues == {}
    assert not loop._session_locks[msg.session_key].locked()


@pytest.mark.asyncio
@pytest.mark.parametrize("full_queue", [False, True])
async def test_failed_save_never_publishes_continuation(
    loop_factory, monkeypatch, full_queue,
):
    loop = _quiet_loop(loop_factory, monkeypatch)
    msg = _message()
    session = loop.sessions.get_or_create(msg.session_key)
    session.metadata[GOAL_STATE_KEY] = {"status": "active", "objective": "Finish work."}
    contexts = []
    original_save = loop.sessions.save
    preserved = [_message(f"preserved-{i}") for i in range(20)] if full_queue else []

    def fail_durable_save(session, *, fsync=False):
        if fsync:
            raise OSError("durable save failed")
        original_save(session)

    async def run(ctx):
        contexts.append(ctx)
        for item in preserved:
            ctx.pending_queue.put_nowait(item)
        ctx.stop_reason = "max_iterations"
        ctx.final_content = "paused"
        ctx.all_messages = [*ctx.initial_messages, {"role": "assistant", "content": "paused"}]
        assert await maybe_continue_turn(ctx)
        return "ok"

    monkeypatch.setattr(loop.sessions, "save", fail_durable_save)
    monkeypatch.setattr(loop, "_state_run", run)
    await asyncio.wait_for(loop._dispatch(msg), 2)
    queued = []
    while not loop.bus.inbound.empty():
        queued.append(loop.bus.inbound.get_nowait())
    assert queued == preserved
    assert not any(internal_continuation_inbound(item.metadata) for item in queued)
    if full_queue:
        assert contexts[0].deferred_continuation is not None
    assert loop._pending_queues == {}
    assert not loop._session_locks[msg.session_key].locked()
    await loop.close_mcp()


@pytest.mark.asyncio
async def test_queue_failure_does_not_increment_or_suppress(loop_factory):
    loop = loop_factory()
    msg = _message()
    session = loop.sessions.get_or_create(msg.session_key)
    session.metadata[GOAL_STATE_KEY] = {"status": "active", "objective": "Work."}
    queue = MagicMock()
    queue.put_nowait.side_effect = RuntimeError("queue failed")
    ctx = TurnContext(
        msg=msg, session_key=msg.session_key, state=TurnState.RUN, turn_id="turn",
        session=session, pending_queue=queue, stop_reason="max_iterations",
        final_content="paused", all_messages=[{"role": "assistant", "content": "paused"}],
    )
    with pytest.raises(RuntimeError, match="queue failed"):
        await maybe_continue_turn(ctx)
    assert "_sustained_goal_continuation_rounds" not in session.metadata
    assert INTERNAL_CONTINUATION_PENDING_META not in msg.metadata
    assert ctx.final_content == "paused"
    assert not ctx.suppress_response


def _assistant(*ids):
    return {"role": "assistant", "content": "working", "tool_calls": [
        {"id": tool_id, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
        for tool_id in ids
    ]}


def _tool(tool_id):
    return {"role": "tool", "tool_call_id": tool_id, "name": "read_file", "content": f"result-{tool_id}"}


@pytest.mark.parametrize("overlap", [0, 2, 4])
def test_complete_run_delta_wins_over_legacy_and_deduplicates_overlap(loop_factory, overlap):
    loop = loop_factory()
    session = loop.sessions.get_or_create("test:checkpoint")
    delta = [_assistant("one"), _tool("one"), _assistant("two"), _tool("two")]
    session.messages = [{"role": "user", "content": "start"}, *deepcopy(delta[:overlap])]
    session.metadata[loop._RUNTIME_CHECKPOINT_KEY] = {
        "turn_messages": deepcopy(delta), "assistant_message": deepcopy(delta[2]),
        "completed_tool_results": [deepcopy(delta[3])], "pending_tool_calls": [],
    }
    assert loop._restore_runtime_checkpoint(session)
    assert [loop._checkpoint_message_key(m) for m in session.messages[1:]] == [
        loop._checkpoint_message_key(m) for m in delta
    ]
    assert not loop._restore_runtime_checkpoint(session)


def test_completed_a_cancelled_b_replay_has_only_one_result_each(loop_factory):
    loop = loop_factory()
    session = loop.sessions.get_or_create("test:checkpoint")
    assistant = _assistant("A", "B")
    session.metadata[loop._RUNTIME_CHECKPOINT_KEY] = {
        "turn_messages": [assistant, _tool("A")], "assistant_message": assistant,
        "completed_tool_results": [_tool("A")],
        "pending_tool_calls": assistant["tool_calls"] + [assistant["tool_calls"][1]],
    }
    assert loop._restore_runtime_checkpoint(session)
    results = [m for m in session.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == ["A", "B"]
    assert results[0]["content"] == "result-A"
    assert "interrupted" in results[1]["content"]


@pytest.mark.parametrize("invalid_delta", [None, {}, "invalid", [{"role": "user"}, None]])
def test_invalid_delta_falls_back_to_legacy_checkpoint(loop_factory, invalid_delta):
    loop = loop_factory()
    session = loop.sessions.get_or_create("test:checkpoint")
    session.metadata[loop._RUNTIME_CHECKPOINT_KEY] = {
        "turn_messages": invalid_delta, "assistant_message": _assistant("A", "B"),
        "completed_tool_results": [_tool("A")],
        "pending_tool_calls": _assistant("B")["tool_calls"],
    }
    assert loop._restore_runtime_checkpoint(session)
    assert [m["role"] for m in session.messages] == ["assistant", "tool", "tool"]
    assert [m["tool_call_id"] for m in session.messages[1:]] == ["A", "B"]


def test_checkpoint_input_is_deeply_snapshotted(loop_factory):
    loop = loop_factory()
    session = loop.sessions.get_or_create("test:checkpoint")
    payload = {"turn_messages": [_assistant("A")], "completed_tool_results": [_tool("A")]}
    expected = deepcopy(payload)
    loop._set_runtime_checkpoint(session, payload)
    payload["turn_messages"][0]["tool_calls"][0]["function"]["arguments"] = "mutated"
    payload["completed_tool_results"][0]["content"] = "mutated"
    payload["turn_messages"].append(_tool("B"))
    assert session.metadata[loop._RUNTIME_CHECKPOINT_KEY] == expected
    durable = SessionManager(loop.workspace).get_or_create(session.key)
    assert durable.metadata[loop._RUNTIME_CHECKPOINT_KEY] == expected


@pytest.mark.asyncio
async def test_real_runner_two_tool_rounds_cancel_third_request_replay(
    loop_factory, monkeypatch,
):
    loop = _quiet_loop(loop_factory, monkeypatch)
    msg = _message()
    third_request = asyncio.Event()
    calls = []

    async def chat(*, messages, **kwargs):
        calls.append(deepcopy(messages))
        if len(calls) <= 2:
            return LLMResponse(content="working", tool_calls=[ToolCallRequest(
                id=f"round-{len(calls)}", name="read_file", arguments={"path": "x"},
            )])
        if len(calls) == 3:
            third_request.set()
            await asyncio.Future()
        return LLMResponse(content="resumed")

    loop.provider.chat_with_retry = chat
    task = asyncio.create_task(loop._dispatch(msg))
    try:
        await asyncio.wait_for(third_request.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    session = loop.sessions.get_or_create(msg.session_key)
    assert [m["role"] for m in session.messages] == ["user", "assistant", "tool", "assistant", "tool"]
    assert loop._RUNTIME_CHECKPOINT_KEY not in session.metadata
    await loop._dispatch(_message("resume"))
    assert [m["tool_call_id"] for m in calls[-1] if m["role"] == "tool"] == ["round-1", "round-2"]
    await loop.close_mcp()


@pytest.mark.asyncio
async def test_real_runner_same_batch_a_saved_b_cancelled_replay(loop_factory, monkeypatch):
    loop = _quiet_loop(loop_factory, monkeypatch)
    msg = _message()
    a_saved = asyncio.Event()
    b_started = asyncio.Event()
    b_cancelled = asyncio.Event()
    original_get = loop.tools.get
    monkeypatch.setattr(loop.tools, "get", lambda name: (
        SimpleNamespace(concurrency_safe=True) if name == "read_file" else original_get(name)
    ))
    original_checkpoint = loop._set_runtime_checkpoint
    requests = []

    def checkpoint(session, payload):
        original_checkpoint(session, payload)
        if any(m.get("tool_call_id") == "A" for m in payload.get("completed_tool_results", [])):
            a_saved.set()

    async def execute(name, arguments):
        if arguments["path"] == "A":
            return "A succeeded"
        b_started.set()
        try:
            await asyncio.Future()
        finally:
            b_cancelled.set()

    async def chat(*, messages, **kwargs):
        requests.append(deepcopy(messages))
        if len(requests) == 1:
            return LLMResponse(content="working", tool_calls=[
                ToolCallRequest(id=tool_id, name="read_file", arguments={"path": tool_id})
                for tool_id in ("A", "B")
            ])
        return LLMResponse(content="resumed")

    monkeypatch.setattr(loop, "_set_runtime_checkpoint", checkpoint)
    monkeypatch.setattr(loop.tools, "execute", execute)
    loop.provider.chat_with_retry = chat
    task = asyncio.create_task(loop._dispatch(msg))
    try:
        await asyncio.wait_for(a_saved.wait(), 2)
        await asyncio.wait_for(b_started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert b_cancelled.is_set()
    session = SessionManager(loop.workspace).get_or_create(msg.session_key)
    results = [m for m in session.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == ["A", "B"]
    assert results[0]["content"] == "A succeeded"
    assert "interrupted" in results[1]["content"]
    await loop._dispatch(_message("resume"))
    assert [m["tool_call_id"] for m in requests[-1] if m["role"] == "tool"] == ["A", "B"]
    await loop.close_mcp()


@pytest.mark.asyncio
async def test_idle_event_and_runtime_cleanup_cannot_overtake_next_turn(loop_factory, monkeypatch):
    from nanobot.bus.runtime_events import TurnRunStatusChanged

    loop = _quiet_loop(loop_factory, monkeypatch)
    publisher = loop._runtime_events()
    idle_entered = asyncio.Event()
    release_idle = asyncio.Event()
    second_waiting = asyncio.Event()
    second_started = asyncio.Event()
    release_second = asyncio.Event()
    order = []

    class ObservedLock(asyncio.Lock):
        calls = 0

        async def acquire(self):
            self.calls += 1
            if self.calls == 2:
                second_waiting.set()
            return await super().acquire()

    async def on_status(event):
        if event.status == "idle" and event.context.metadata.get("label") == "first":
            idle_entered.set()
            await release_idle.wait()
            order.append("first_idle")

    async def process(msg, **kwargs):
        publisher.record_turn_runtime(msg.session_key, msg.content)
        if msg.content == "second":
            order.append("second_start")
            second_started.set()
            await release_second.wait()
        return None

    monkeypatch.setattr(loop, "_process_message", process)
    first = _message("first", metadata={"label": "first"})
    loop._session_locks[first.session_key] = ObservedLock()
    unsubscribe = loop.runtime_events.subscribe(on_status, TurnRunStatusChanged)
    first_task = asyncio.create_task(loop._dispatch(first))
    second_task = None
    try:
        await asyncio.wait_for(idle_entered.wait(), 2)
        second_task = asyncio.create_task(loop._dispatch(_message("second")))
        await asyncio.wait_for(second_waiting.wait(), 2)
        assert not second_started.is_set()
        release_idle.set()
        await asyncio.wait_for(second_started.wait(), 2)
        await asyncio.wait_for(first_task, 2)
        assert publisher._turn_runtime[first.session_key] == "second"
        assert order == ["first_idle", "second_start"]
    finally:
        release_idle.set()
        release_second.set()
        unsubscribe()
        tasks = [first_task, *([second_task] if second_task is not None else [])]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
