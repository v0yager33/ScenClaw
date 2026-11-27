"""Offline regressions for runner orchestration, cancellation and run checkpoints."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from nanobot.agent import context_compactor as compactor_module
from nanobot.agent.context_compactor import ContextCompactor
from nanobot.agent.hook import AgentHook
from nanobot.agent.runner import AgentRunner, AgentRunSpec
from nanobot.agent.tools.base import Tool
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.providers.base import LLMResponse, ToolCallRequest
from nanobot.utils.runtime import EMPTY_FINAL_RESPONSE_MESSAGE, resolve_llm_timeout_s


class _OfflineEncoding:
    """Bounded, deterministic token stub; production token counting is unchanged."""

    def encode(self, text):
        return [text[i:i + 4] for i in range(0, len(text), 4)]

    def decode(self, tokens):
        return "".join(tokens)


@pytest.fixture(autouse=True)
def offline_tokens(monkeypatch):
    """Never download tiktoken data while exercising orchestration."""
    encoding = _OfflineEncoding()
    monkeypatch.setattr("tiktoken.get_encoding", lambda *args, **kwargs: encoding)
    monkeypatch.setattr(compactor_module, "_encoding", lambda: encoding)


class _Tool(Tool):
    def __init__(self, name, execute):
        self._name = name
        self._execute = execute

    @property
    def name(self):
        return self._name

    @property
    def description(self):
        return self._name

    @property
    def parameters(self):
        return {"type": "object", "properties": {}}

    @property
    def read_only(self):
        return True

    async def execute(self, **kwargs):
        return await self._execute(**kwargs)


class _Provider:
    supports_progress_deltas = True

    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    async def chat_with_retry(self, **kwargs):
        self.requests.append(deepcopy(kwargs))
        reply = next(self.replies)
        return await reply() if callable(reply) else reply

    async def chat_stream_with_retry(self, **kwargs):
        return await self.chat_with_retry(**kwargs)


def _reply(content="done", *, finish_reason="stop", calls=()):
    return LLMResponse(
        content=content, finish_reason=finish_reason, tool_calls=list(calls),
        usage={"prompt_tokens": 1, "completion_tokens": 1},
    )


def _call(name, call_id=None):
    return ToolCallRequest(id=call_id or name, name=name, arguments={})


def _spec(**kwargs):
    return AgentRunSpec(**{
        "initial_messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "initial task"},
        ],
        "tools": ToolRegistry(), "model": "offline", "max_iterations": 8,
        "max_tool_result_chars": 1000, "llm_timeout_s": 0.1,
        **kwargs,
    })


async def _record(payload, checkpoints):
    checkpoints.append(payload)


@pytest.mark.parametrize("raw, expected", [
    (None, 300.0), ("invalid", 300.0), (" ", 300.0),
    ("nan", 300.0), ("inf", 300.0), ("0", None), ("-1", None), (" 0.01 ", 0.01),
])
def test_timeout_environment_policy(monkeypatch, raw, expected):
    monkeypatch.delenv("NANOBOT_LLM_TIMEOUT_S", raising=False)
    if raw is not None:
        monkeypatch.setenv("NANOBOT_LLM_TIMEOUT_S", raw)
    assert resolve_llm_timeout_s() == expected
    assert resolve_llm_timeout_s(0.02) == 0.02


@pytest.mark.parametrize("request_kind", ["main", "no_tools", "empty_retry", "budget_finalization", "summary"])
@pytest.mark.parametrize("use_environment", [False, True])
async def test_nonstream_requests_timeout_and_reap_provider(monkeypatch, request_kind, use_environment):
    cancelled = asyncio.Event()

    async def stalled():
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setenv("NANOBOT_LLM_TIMEOUT_S", "0.01")
    spec = _spec(llm_timeout_s=None if use_environment else 0.01)
    provider = _Provider(stalled)
    runner = AgentRunner(provider)
    if request_kind == "main":
        result = await asyncio.wait_for(runner.run(spec), 1)
        assert result.stop_reason == "error" and "timed out" in result.error
    elif request_kind == "no_tools":
        result = await asyncio.wait_for(runner._request_no_tools(spec, spec.initial_messages), 1)
        assert result.finish_reason == "error" and result.error_kind == "timeout"
    elif request_kind == "empty_retry":
        provider.replies = iter([_reply(""), _reply(""), stalled])
        result = await asyncio.wait_for(runner.run(spec), 1)
        assert result.stop_reason == "error" and "timed out" in result.error
        assert provider.requests[-1]["tools"] is None
    elif request_kind == "budget_finalization":
        spec.max_iterations = 0
        spec.max_iterations_message = "budget exhausted"
        result = await asyncio.wait_for(runner.run(spec), 1)
        assert result.stop_reason == "max_iterations"
        assert result.final_content == "budget exhausted"
    else:
        compactor = ContextCompactor(provider, "offline", budget=1000, llm_timeout_s=spec.llm_timeout_s)
        summary = await asyncio.wait_for(compactor._summarize([
            {"role": "assistant", "content": "preserved note"},
        ]), 1)
        assert "mechanical digest" in summary and "preserved note" in summary
        assert compactor.take_usage() == {}
    assert cancelled.is_set()


@pytest.mark.parametrize("timeout", [0, -1])
@pytest.mark.parametrize("request_kind", ["main", "no_tools", "summary"])
async def test_explicit_disabled_timeout_never_wraps_request(monkeypatch, timeout, request_kind):
    monkeypatch.setenv("NANOBOT_LLM_TIMEOUT_S", "0.00001")
    wait_for = AsyncMock(side_effect=AssertionError("disabled timeout must not use wait_for"))
    monkeypatch.setattr(asyncio, "wait_for", wait_for)
    provider = _Provider(_reply("<summary>done</summary>"))
    runner = AgentRunner(provider)
    spec = _spec(llm_timeout_s=timeout)
    if request_kind == "main":
        assert (await runner.run(spec)).stop_reason == "completed"
    elif request_kind == "no_tools":
        assert (await runner._request_no_tools(spec, spec.initial_messages)).finish_reason == "stop"
    else:
        compactor = ContextCompactor(provider, "offline", budget=1000, llm_timeout_s=timeout)
        assert await compactor._summarize([]) == "done"
    wait_for.assert_not_awaited()


@pytest.mark.parametrize("progress_only", [False, True])
@pytest.mark.parametrize("stalled", [False, True])
async def test_streaming_keeps_provider_idle_timeout_semantics(monkeypatch, progress_only, stalled):
    class StreamingHook(AgentHook):
        def wants_streaming(self):
            return not progress_only

    async def stream():
        if stalled:
            raise asyncio.TimeoutError("provider idle timeout")
        return _reply("healthy stream")

    wait_for = AsyncMock(side_effect=AssertionError("stream must not use outer wall timeout"))
    monkeypatch.setattr(asyncio, "wait_for", wait_for)
    result = await AgentRunner(_Provider(stream)).run(_spec(
        hook=StreamingHook(), progress_callback=AsyncMock() if progress_only else None,
        llm_timeout_s=0.00001,
    ))
    assert result.stop_reason == ("error" if stalled else "completed")
    if stalled:
        assert "stream stalled" in result.error
    wait_for.assert_not_awaited()


def test_make_compactor_passes_run_timeout():
    compactor = AgentRunner(_Provider())._make_compactor(_spec(
        context_compaction=True, context_window_tokens=10000, llm_timeout_s=0.01,
    ))
    assert compactor is not None and compactor.llm_timeout_s == 0.01


@pytest.mark.parametrize("failure", ["tool", "llm", "empty"])
@pytest.mark.parametrize("exhaust_budget", [False, True])
async def test_injection_recovery_clears_error_only_after_real_completion(failure, exhaust_budget):
    checkpoints = []
    hook = AgentHook()
    hook.on_error = AsyncMock()
    hook.after_run = AsyncMock()
    tools = ToolRegistry()
    tools.register(_Tool("broken", AsyncMock(side_effect=RuntimeError("tool exploded"))))
    if failure == "tool":
        replies = [_reply("", calls=[_call("broken")])]
        expected_error = "tool exploded"
        failure_iterations = 1
    elif failure == "llm":
        replies = [_reply("model failed", finish_reason="error")]
        expected_error = "Assistant reply unavailable"
        failure_iterations = 1
    else:
        replies = [_reply(""), _reply(""), _reply("")]
        expected_error = EMPTY_FINAL_RESPONSE_MESSAGE
        failure_iterations = 2
    provider = _Provider(*replies, _reply("recovered answer"))
    delivered = False

    async def inject():
        nonlocal delivered
        if not delivered:
            delivered = True
            return [{"role": "user", "content": "recover now"}]
        return []

    spec = _spec(
        tools=tools, fail_on_tool_error=True, hook=hook, injection_callback=inject,
        checkpoint_callback=lambda p: _record(p, checkpoints),
        max_iterations=failure_iterations if exhaust_budget else failure_iterations + 1,
        finalize_on_max_iterations=False, max_iterations_message="budget exhausted",
    )
    result = await asyncio.wait_for(AgentRunner(provider).run(spec), 1)
    assert result.had_injections
    assert any(expected_error in str(m.get("content")) for m in result.messages)
    assert checkpoints[-1]["turn_messages"] == result.messages[len(spec.initial_messages):]
    assert any(m.get("content") == "recover now" for m in checkpoints[-1]["turn_messages"])
    if exhaust_budget:
        assert result.stop_reason == "max_iterations"
        assert result.error is not None and result.final_content == "budget exhausted"
        hook.on_error.assert_awaited_once()
    else:
        assert result.final_content == "recovered answer"
        assert result.stop_reason == "completed" and result.error is None
        hook.on_error.assert_not_awaited()
        assert hook.after_run.await_args.args[0].error is None
        if failure == "tool":
            assert result.tool_events[0]["status"] == "error"


@pytest.mark.parametrize("failure", ["child_cancel", "parent_cancel", "base_exception"])
async def test_parallel_exit_reaps_all_siblings_and_preserves_original(failure):
    started = asyncio.Event()
    released = asyncio.Event()
    captured = []
    original = asyncio.CancelledError("original cancellation")

    async def sibling():
        captured.append(asyncio.current_task())
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            released.set()

    async def fails():
        await started.wait()
        if failure == "parent_cancel":
            await asyncio.Event().wait()
        raise original

    tools = ToolRegistry()
    tools.register(_Tool("sibling", sibling))
    tools.register(_Tool("fails", fails))
    runner = AgentRunner(_Provider())
    if failure == "base_exception":
        class Abort(BaseException):
            pass

        original = Abort("original failure")
        real_run_tool = runner._run_tool

        async def run_tool(spec, call, *args):
            if call.name == "fails":
                await started.wait()
                raise original
            return await real_run_tool(spec, call, *args)

        runner._run_tool = run_tool
    task = asyncio.create_task(runner._execute_tools(
        _spec(tools=tools, concurrent_tools=True), [_call("fails"), _call("sibling")], {}, {},
    ))
    await asyncio.wait_for(started.wait(), 1)
    if failure == "parent_cancel":
        task.cancel("original cancellation")
    with pytest.raises(type(original)) as caught:
        await asyncio.wait_for(task, 1)
    if failure != "parent_cancel":
        assert caught.value is original
    else:
        assert caught.value.args == ("original cancellation",)
    assert released.is_set() and all(t.done() for t in captured)


@pytest.mark.parametrize("callback", [False, True])
async def test_execute_tools_legacy_signature_and_source_order(callback):
    second_done = asyncio.Event()
    completed = []

    async def first():
        await second_done.wait()
        return "first result"

    async def second():
        second_done.set()
        return "second result"

    tools = ToolRegistry()
    tools.register(_Tool("first", first))
    tools.register(_Tool("second", second))

    async def on_completed(call, result, event, error):
        completed.append((call.id, result, event["status"], error))

    kwargs = {"on_tool_completed": on_completed} if callback else {}
    results, events, error = await asyncio.wait_for(AgentRunner(_Provider())._execute_tools(
        _spec(tools=tools, concurrent_tools=True), [_call("first"), _call("second")], {}, {}, **kwargs,
    ), 1)
    assert results == ["first result", "second result"]
    assert [event["name"] for event in events] == ["first", "second"] and error is None
    if callback:
        assert [entry[0] for entry in completed] == ["second", "first"]
        assert all(entry[2:] == ("ok", None) for entry in completed)


async def test_cancel_third_request_preserves_two_tool_rounds_and_injection():
    checkpoints = []
    entered_third = asyncio.Event()
    tools = ToolRegistry()
    tools.register(_Tool("probe", AsyncMock(return_value="evidence")))

    async def third():
        entered_third.set()
        await asyncio.Event().wait()

    provider = _Provider(
        _reply("round one", calls=[_call("probe", "c1")]),
        _reply("round two", calls=[_call("probe", "c2")]), third,
    )
    spec = _spec(
        tools=tools, checkpoint_callback=lambda p: _record(p, checkpoints),
        injection_callback=AsyncMock(side_effect=[[{"role": "user", "content": "follow up"}], []]),
    )
    initial = deepcopy(spec.initial_messages)
    task = asyncio.create_task(AgentRunner(provider).run(spec))
    await asyncio.wait_for(entered_third.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    delta = checkpoints[-1]["turn_messages"]
    assert [m["tool_call_id"] for m in delta if m["role"] == "tool"] == ["c1", "c2"]
    assert any(m.get("content") == "follow up" for m in delta)
    assert not any(m in initial or m["role"] == "system" for m in delta)
    assert spec.initial_messages == initial
    assert checkpoints[-1]["pending_tool_calls"] == []


@pytest.mark.parametrize("parallel", [False, True])
async def test_partial_batch_keeps_success_and_pending_cancelled_call(parallel):
    checkpoints = []
    first_saved = asyncio.Event()
    normalized = []
    tools = ToolRegistry()
    tools.register(_Tool("first", AsyncMock(return_value=None)))

    async def second():
        await first_saved.wait()
        raise asyncio.CancelledError("second cancelled")

    tools.register(_Tool("second", second))
    provider = _Provider(_reply("batch", calls=[_call("first"), _call("second")]))
    runner = AgentRunner(provider)
    real_normalize = runner._normalize_tool_result

    def normalize(spec, call_id, name, result):
        normalized.append(call_id)
        return real_normalize(spec, call_id, name, result)

    runner._normalize_tool_result = normalize

    async def checkpoint(payload):
        checkpoints.append(payload)
        if payload["completed_tool_results"]:
            first_saved.set()

    with pytest.raises(asyncio.CancelledError, match="second cancelled"):
        await asyncio.wait_for(runner.run(_spec(
            tools=tools, concurrent_tools=parallel, checkpoint_callback=checkpoint,
        )), 1)
    last = checkpoints[-1]
    assert normalized == ["first"]
    assert [call["id"] for call in last["pending_tool_calls"]] == ["second"]
    assert last["completed_tool_results"] == [{
        "role": "tool", "tool_call_id": "first", "name": "first",
        "content": "(first completed with no output)",
    }]
    assert last["turn_messages"][1:] == last["completed_tool_results"]
    assert checkpoints[0]["completed_tool_results"] == []
    assert len(checkpoints[0]["turn_messages"]) == 1


async def test_checkpoints_deepcopy_nested_data_and_do_not_renormalize_results():
    checkpoints = []
    tools = ToolRegistry()
    tools.register(_Tool("probe", AsyncMock(return_value=[{"type": "text", "text": "evidence"}])))
    provider = _Provider(_reply("batch", calls=[_call("probe")]), _reply("done"))
    runner = AgentRunner(provider)
    real_normalize = runner._normalize_tool_result
    normalized = []

    def normalize(*args):
        normalized.append(args[1])
        return real_normalize(*args)

    runner._normalize_tool_result = normalize
    async def checkpoint(payload):
        checkpoints.append(payload)
        if payload["phase"] == "awaiting_tools":
            payload["assistant_message"]["tool_calls"][0]["function"]["name"] = "mutated"
            payload["pending_tool_calls"][0]["id"] = "mutated"

    spec = _spec(tools=tools, checkpoint_callback=checkpoint)
    result = await asyncio.wait_for(runner.run(spec), 1)
    assert normalized == ["probe"]
    assert sum(m["role"] == "tool" for m in result.messages) == 1
    final = checkpoints[-1]
    assert final["turn_messages"] == result.messages[len(spec.initial_messages):]
    assert final["turn_messages"][0]["tool_calls"][0]["function"]["name"] == "probe"
    partial = next(p for p in checkpoints if p["phase"] == "tools_completed")
    partial["completed_tool_results"][0]["content"][0]["text"] = "changed checkpoint"
    assert final["turn_messages"][1]["content"][0]["text"] == "evidence"
    result.messages[3]["content"][0]["text"] = "changed run"
    assert final["turn_messages"][1]["content"][0]["text"] == "evidence"


async def test_length_recovery_checkpoint_preserves_appends_before_next_request_cancels():
    checkpoints = []
    entered = asyncio.Event()

    async def stalled():
        entered.set()
        await asyncio.Event().wait()

    provider = _Provider(_reply("unfinished", finish_reason="length"), stalled)
    task = asyncio.create_task(AgentRunner(provider).run(_spec(
        checkpoint_callback=lambda p: _record(p, checkpoints),
    )))
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert checkpoints[-1]["phase"] == "length_recovery"
    assert [m["role"] for m in checkpoints[-1]["turn_messages"]] == ["assistant", "user"]
    assert checkpoints[-1]["turn_messages"][0]["content"] == "unfinished"


async def test_compactor_timeout_builds_real_compacted_view_without_mutating_history():
    cancelled = asyncio.Event()

    async def stalled():
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    messages = _spec().initial_messages
    for i in range(6):
        messages.extend([
            {"role": "assistant", "content": f"note {i}",
             "tool_calls": [_call("probe", f"c{i}").to_openai_tool_call()]},
            {"role": "tool", "tool_call_id": f"c{i}", "name": "probe", "content": "evidence " * 100},
        ])
    original = deepcopy(messages)
    compactor = ContextCompactor(_Provider(stalled), "offline", budget=1000, llm_timeout_s=0.01)
    def measure(view):
        return sum(len(str(m)) // 4 for m in view)

    view = await asyncio.wait_for(compactor.maybe_compact(messages, measure), 1)
    assert cancelled.is_set() and compactor.compactions == 1
    assert messages == original
    assert "mechanical digest" in view[1]["content"]
    assert "initial task" in view[1]["content"]
    assert compactor.take_usage() == {}


async def test_zero_budget_injection_is_appended_without_changing_initial_history():
    checkpoints = []
    spec = _spec(
        max_iterations=0, finalize_on_max_iterations=False, max_iterations_message="budget exhausted",
        checkpoint_callback=lambda p: _record(p, checkpoints),
        injection_callback=AsyncMock(return_value=[{"role": "user", "content": "late followup"}]),
    )
    initial = deepcopy(spec.initial_messages)
    result = await AgentRunner(_Provider()).run(spec)
    assert result.messages[:len(initial)] == initial
    assert checkpoints[-1]["turn_messages"] == [
        {"role": "user", "content": "late followup"},
        {"role": "assistant", "content": "budget exhausted"},
    ]


async def test_same_runner_concurrent_runs_have_independent_checkpoint_boundaries():
    provider = _Provider(_reply("first done"), _reply("second done"))
    runner = AgentRunner(provider)
    first_checkpoints, second_checkpoints = [], []
    first = _spec(checkpoint_callback=lambda p: _record(p, first_checkpoints))
    second = _spec(
        initial_messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "old task"},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "new task"},
        ],
        checkpoint_callback=lambda p: _record(p, second_checkpoints),
    )
    results = await asyncio.wait_for(asyncio.gather(runner.run(first), runner.run(second)), 1)
    assert first_checkpoints[-1]["turn_messages"] == results[0].messages[len(first.initial_messages):]
    assert second_checkpoints[-1]["turn_messages"] == results[1].messages[len(second.initial_messages):]
    assert len(first_checkpoints[-1]["turn_messages"]) == len(second_checkpoints[-1]["turn_messages"]) == 1
