"""MCP service boundaries; runtime tests use a test process double, not AFSIM."""
import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from nanobot.afsim.reference_trace import TRACE_SCHEMA, ReferenceTrace
from nanobot.afsim.rsi_mcp import ApprovedScenario, Handbook, Runtime


def test_authorized_source_must_match_hash_and_profile(tmp_path):
    path = tmp_path / "scenario.txt"
    safe = b"end_time 1 sec\n"
    path.write_bytes(safe)
    with pytest.raises(ValueError, match="hash"):
        ApprovedScenario.from_file("sample", path, "0" * 64)
    assert ApprovedScenario.from_file("sample", path, hashlib.sha256(safe).hexdigest()).source == safe
    outside = b"include_once elsewhere.txt\n"
    path.write_bytes(outside)
    with pytest.raises(ValueError, match="profile"):
        ApprovedScenario.from_file("sample", path, hashlib.sha256(outside).hexdigest())


@pytest.fixture
def local_references(tmp_path):
    docs, demos = tmp_path / "docs", tmp_path / "demos"
    docs.mkdir()
    (demos / "traffic_demos").mkdir(parents=True)
    for filename, anchor, *_ in Handbook.SECTIONS:
        (docs / filename).write_text(f'<title>AFSIM 2.9.0 Documentation</title>'
                                     f'<section id="{anchor}"><p>uniquehiddenphrase</p></section>', encoding="utf-8")
    for _, relative, first, last, markers, *_ in Handbook.EXAMPLES:
        rows = ["uniquehiddenphrase"] * last
        rows[first - 1], rows[last - 1] = markers
        (demos / relative).write_text("\n".join(rows), encoding="utf-8")
    return docs, demos


def test_handbook_search_returns_local_metadata_without_raw_text(local_references):
    docs, _ = local_references
    handbook = Handbook(docs)
    response = handbook.search("event_output 目录", 1)
    hit, = response["hits"]
    assert response["access"] == "local_locators_only"
    assert hit["version"] == "2.9.0" and hit["source"].endswith("event_output.html#event_output.file")
    assert "directory" in hit["summary"] and "excerpt" not in hit
    assert handbook.search("仿真 定时", 1)["hits"][0]["source"].endswith("execute.html#overview")
    assert not handbook.search("uniquehiddenphrase", 4)["hits"]
    assert "uniquehiddenphrase" not in json.dumps(handbook.search("event_output", 4))
    assert not handbook.search_examples("traffic", 4)["hits"]


def test_demo_search_returns_only_selected_files_and_original_line_numbers(local_references):
    docs, demos = local_references
    (demos / "outside.txt").write_text("Not indexed", encoding="utf-8")
    handbook = Handbook(docs, demos)
    hit, = handbook.search_examples("海上交通 event_output", 1)["hits"]
    assert hit["example_id"] == "sea-traffic-output" and hit["source"].endswith("/traffic_demos/4th_sea_traffic.txt")
    assert (hit["first_line"], hit["last_line"]) == (22, 23)
    assert not handbook.search_examples("outside.txt uniquehiddenphrase", 4)["hits"]
    assert "uniquehiddenphrase" not in json.dumps(handbook.search_examples("traffic", 4))
    (demos / "traffic_demos/event_pipe.txt").write_text("relocated", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected demo location"):
        Handbook(docs, demos)


def test_reference_with_unexpected_version_or_anchor_is_rejected(local_references):
    docs, _ = local_references
    (docs / "execute.html").write_text('<title>AFSIM 2.9.0 Documentation</title>', encoding="utf-8")
    with pytest.raises(ValueError, match="missing anchor"):
        Handbook(docs)


def test_opt_in_trace_separates_sources_and_omits_raw_query(local_references, tmp_path):
    docs, demos = local_references
    assert "trace" not in Handbook(docs, demos).search("event_output", 1)
    trace = ReferenceTrace(tmp_path)
    handbook = Handbook(docs, demos, trace=trace)
    receipts = [handbook.search("事件 目录 should-not-be-persisted", 1),
                handbook.search_examples("海上交通例子 event_output should-not-be-persisted", 1),
                handbook.search("unrecognized-private-token", 1)]
    reference_file = trace.directory / "handbook.jsonl"
    examples_file = trace.directory / "examples.jsonl"
    docs_raw = reference_file.read_text(encoding="utf-8")
    demos_raw = examples_file.read_text(encoding="utf-8")
    for raw in (docs_raw, demos_raw):
        assert not any(secret in raw for secret in ("private-token", "should-not-be-persisted", "uniquehiddenphrase",
                                                     "file:///", str(tmp_path)))
    docs_rows = [json.loads(row) for row in docs_raw.splitlines()]
    demo_row = json.loads(demos_raw)
    for index, row in enumerate((docs_rows[0], demo_row, docs_rows[1]), 1):
        assert row["schema"] == TRACE_SCHEMA and row["session_id"] == trace.session_id and row["sequence"] == index
        assert receipts[index - 1]["trace"] == {"status": "recorded", "trace_id": row["trace_id"]}
    assert docs_rows[0]["kind"] == "handbook" and demo_row["kind"] == "examples"
    assert docs_rows[0]["request"]["matched_catalog_terms"] == ["directory", "event_output"]
    assert docs_rows[0]["result"]["hits"][0]["anchor"] == "event_output.file"
    assert demo_row["result"]["hits"][0]["first_line"] == 22
    assert docs_rows[1]["request"]["matched_catalog_terms"] == []
    assert docs_rows[1]["result"] == {"outcome": "no_hit", "hits": []}
    assert docs_rows[0]["catalog_sha256"] == docs_rows[1]["catalog_sha256"] != demo_row["catalog_sha256"]


def test_trace_cap_and_write_errors_do_not_change_reference_results(local_references, tmp_path, monkeypatch):
    docs, demos = local_references
    capped = ReferenceTrace(tmp_path)
    monkeypatch.setattr(capped, "MAX_LOOKUPS", 1)
    handbook = Handbook(docs, demos, trace=capped)
    first = handbook.search("event_output", 1)
    another = handbook.search("event_output", 1)
    assert first["hits"] == another["hits"] and another["trace"] == {"status": "limit_reached"}
    assert len((capped.directory / "handbook.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    failed = ReferenceTrace(tmp_path)
    (failed.directory / "handbook.jsonl").mkdir()
    handbook = Handbook(docs, demos, trace=failed)
    assert handbook.search("event_output", 1)["trace"] == {"status": "write_failed"}
    assert handbook.search_examples("sea traffic", 1)["trace"] == {"status": "write_failed"}
    assert not (failed.directory / "examples.jsonl").exists()


class ProcessDouble:
    def __init__(self, *, hang=False):
        self.returncode = None
        self.hang = hang
        self.stop = asyncio.Event()
        self.killed = False

    async def wait(self):
        if self.hang:
            await self.stop.wait()
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = 1
        self.stop.set()


def runtime(tmp_path: Path, timeout: float = 1):
    exe = tmp_path / "mission.exe"
    exe.touch()
    source = b"end_time 1 sec\n"
    return Runtime(exe, tmp_path, [ApprovedScenario("sample", source, hashlib.sha256(source).hexdigest())], timeout)


@pytest.mark.asyncio
async def test_runtime_ids_reuse_evidence_hash_pagination_and_missing(tmp_path, monkeypatch):
    service = runtime(tmp_path)
    launches = []
    raw = (b"0.0 PLATFORM_ADDED first\n"
           b"line two mentions PLATFORM_ADDED but is not an event header\n"
           b"1.0 SENSOR_TRACK_INITIATED first second\n"
           b"2.0 PLATFORM_ADDED second\n")

    async def spawn(executable, entry, *, cwd, stdout, **_):
        assert entry == "scenario.txt" and Path(executable) == service.executable
        assert (cwd / entry).read_bytes() == service.scenarios["sample"].source
        launches.append(cwd)
        stdout.write(b"Simulation complete\n")
        (cwd / "output" / "events.evt").write_bytes(raw)
        return ProcessDouble()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert (await service.start("unregistered"))["error"] == "unknown_scenario"
    assert (await service.status("0" * 32, 0))["error"] == "unknown_run_id"
    receipt = await service.start("sample")
    run_id = receipt["run_id"]
    assert service.evidence(run_id, "events", 1, 2)["error"] == "run_not_finished"
    again = await service.start("sample")
    assert again["run_id"] == run_id and again["reused"]
    status = await service.status(run_id, 1)
    assert status["state"] == "exited" and status["simulation_complete_marker"] and len(launches) == 1
    page = service.evidence(run_id, "events", 2, 1)
    assert page["sha256"] == hashlib.sha256(raw).hexdigest()
    assert page["next_line"] == 3 and page["lines"] == [
        {"line": 2, "text": "line two mentions PLATFORM_ADDED but is not an event header", "truncated": False},
    ]
    first = service.evidence(run_id, "events", 1, 1, "PLATFORM_ADDED")
    second = service.evidence(run_id, "events", first["next_line"], 1, "PLATFORM_ADDED")
    assert [first["lines"][0]["line"], second["lines"][0]["line"]] == [1, 4]
    assert second["matched_lines"] == 2 and second["next_line"] is None
    assert first["sha256"] == second["sha256"] == page["sha256"]
    empty = service.evidence(run_id, "events", 1, 1, "SENSOR_DETECTION_ATTEMPT")
    assert empty["matched_lines"] == 0 and not empty["lines"] and empty["next_line"] is None
    assert service.evidence(run_id, "events", 9, 1)["lines"] == []
    assert service.evidence(run_id, "stdout", 1, 1, "PLATFORM_ADDED")["error"] == "event_type_requires_events"
    assert json.loads((launches[0] / "status.json").read_bytes()) == status
    (launches[0] / "output" / "events.evt").unlink()
    assert service.evidence(run_id, "events", 1, 2)["error"] == "evidence_unavailable"
    assert service.evidence("1" * 32, "events", 1, 2)["error"] == "unknown_run_id"
    await service.close()


@pytest.mark.asyncio
async def test_runtime_timeout_kills_and_cannot_report_complete(tmp_path, monkeypatch):
    service = runtime(tmp_path, timeout=0.01)
    process = ProcessDouble(hang=True)

    async def spawn(*_args, **_kwargs):
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    run = await service.start("sample")
    status = await service.status(run["run_id"], 1)
    assert process.killed and status["state"] == "timed_out"
    assert status["process_started"] and not status["simulation_complete_marker"]
    await service.close()


@pytest.mark.asyncio
async def test_process_launch_failure_is_not_an_exit(tmp_path, monkeypatch):
    service = runtime(tmp_path)

    async def spawn(*_args, **_kwargs):
        raise OSError("fixture launch failure")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    receipt = await service.start("sample")
    status = await service.status(receipt["run_id"], 1)
    assert status["state"] == "launch_failed" and not status["process_started"] and status["exit_code"] is None
    await service.close()
