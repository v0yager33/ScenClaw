"""Local stdio MCP services for reference lookup and approved non-combat runs."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal
from uuid import uuid4

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field
from typing_extensions import Annotated

from nanobot.afsim.code_strategies import noncombat_profile_errors
from nanobot.afsim.reference_trace import ReferenceKind, ReferenceLocator, ReferenceTrace

ScenarioID = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,47}$")]
RunID = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
EvidenceKind = Literal["stdout", "events"]
EventType = Literal["PLATFORM_ADDED", "SENSOR_DETECTION_ATTEMPT", "SENSOR_TRACK_INITIATED"]
_EVENT_HEADER = re.compile(r"^[ \t]*[0-9]+(?:\.[0-9]+)?[ \t]+([A-Z_]+)(?=[ \t]|$)", re.ASCII)
EVIDENCE = {"stdout": Path("mission_stdout.txt"), "events": Path("output/events.evt")}
MAX_EVIDENCE_BYTES = 8 * 1024 * 1024
READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


class _Anchors(HTMLParser):
    def __init__(self, document: str):
        super().__init__()
        self.ids: set[str] = set()
        self.feed(document)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.ids.update(value for key, value in attrs if key == "id" and value is not None)


def _bounded_reference(root: Path, relative: str) -> tuple[Path, str]:
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Reference must be a file inside its configured root")
    with path.open("rb") as stream:
        raw = stream.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError("Reference exceeds the local check size limit")
    return path, raw.decode("utf-8-sig")


class Handbook:
    """Search curated locator metadata, never installed handbook or demo text."""

    SECTIONS = (
        ("event_output.html", "event_output.file", "event_output directory log events",
         "Create the target directory before running; review the event log destination."),
        ("execute.html", "overview", "execute absolute interval clock deterministic timing",
         "For exact test timestamps prefer absolute scheduling; periodic scheduling may offset the first tick."),
        ("event_pipe.html", "event_pipe.file", "event_pipe replay aer output",
         "Locate the configuration for a replay output file, distinct from a text event log."),
        ("mission.html", "overview", "mission executable simulation startup",
         "Locate the runner overview when distinguishing startup problems from results."),
    )
    EXAMPLES = (
        ("sea-traffic-output", "traffic_demos/4th_sea_traffic.txt", 22, 23, ("event_output", "event_pipe"),
         "traffic sea event_output event_pipe replay output example log scenario",
         "Scenario entry illustrating distinct destinations for text logs and replay. It is not a standalone snippet."),
        ("traffic-replay-file", "traffic_demos/event_pipe.txt", 10, 12, ("event_pipe", "end_event_pipe"),
         "traffic event_pipe replay aer example",
         "A traffic demo configuration fragment for the replay destination; not a complete scenario."),
    )
    ALIASES = {"仿真": "simulation", "事件": "event_output", "日志": "log", "目录": "directory",
               "时钟": "clock", "定时": "timing", "时间": "timing", "回放": "replay", "启动": "startup",
               "输出": "output", "交通": "traffic", "海上": "sea", "示例": "example", "想定": "scenario"}

    def __init__(self, root: Path, demos_root: Path | None = None, *, trace: ReferenceTrace | None = None):
        root = root.resolve(strict=True)
        self.trace = trace
        self.entries: list[tuple[str, dict, ReferenceLocator]] = []
        self.examples: list[tuple[str, dict, ReferenceLocator]] = []
        for filename, anchor, keywords, summary in self.SECTIONS:
            path, document = _bounded_reference(root, filename)
            if "AFSIM 2.9.0 Documentation" not in document or anchor not in _Anchors(document).ids:
                raise ValueError(f"Unsupported handbook version or missing anchor: {filename}#{anchor}")
            locator = ReferenceLocator(f"{filename}#{anchor}", filename, summary, anchor=anchor)
            self.entries.append((keywords, {"title": filename.removesuffix(".html"), "version": "2.9.0",
                                            "source": f"{path.as_uri()}#{anchor}", **locator.row()}, locator))
        if demos_root is not None:
            demos_root = demos_root.resolve(strict=True)
            for name, relative, first, last, markers, keywords, summary in self.EXAMPLES:
                path, document = _bounded_reference(demos_root, relative)
                lines = document.splitlines()
                if len(lines) < last or (lines[first - 1].split()[:1], lines[last - 1].split()[:1]) != (
                    [markers[0]], [markers[1]],
                ):
                    raise ValueError(f"Expected demo location is unavailable: {relative}")
                locator = ReferenceLocator(name, relative, summary, first_line=first, last_line=last)
                self.examples.append((keywords, {"example_id": name, "source": path.as_uri(), **locator.row()}, locator))

    def _search(self, entries: list[tuple[str, dict, ReferenceLocator]], query: str, limit: int, corpus: str,
                kind: ReferenceKind) -> dict:
        query = query.lower()
        extra = " ".join(value for alias, value in self.ALIASES.items() if alias in query)
        tokens = set(re.findall(r"[a-z0-9_-]{2,}", query + " " + extra))
        scored = [(len(tokens.intersection(keywords.split())), hit, ref) for keywords, hit, ref in entries]
        scored.sort(key=lambda option: -option[0])
        hits = [(hit, ref) for score, hit, ref in scored if score][:limit]
        result = {"corpus": corpus, "access": "local_locators_only", "hits": [hit.copy() for hit, _ in hits]}
        if self.trace is not None:
            result["trace"] = self.trace.append(kind, limit, tokens, [(terms, ref) for terms, _, ref in entries],
                                                [ref for _, ref in hits])
        return result

    def search(self, query: str, limit: int) -> dict:
        return self._search(self.entries, query, limit, "local-afsim-2.9-handbook-selected-sections", "handbook")

    def search_examples(self, query: str, limit: int) -> dict:
        return self._search(self.examples, query, limit, "local-afsim-demo-selected-locations", "examples")


def _docs_server(book: Handbook) -> FastMCP:
    server = FastMCP("afsim-handbook")
    annotations = READ_ONLY if book.trace is None else ToolAnnotations(
        readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False,
    )

    @server.tool(annotations=annotations)
    def search_handbook(query: Annotated[str, Field(min_length=2, max_length=160)],
                        limit: Annotated[int, Field(ge=1, le=4)] = 3) -> dict:
        """Find local AFSIM 2.9.0 handbook locations on scheduling, startup and outputs. Returns locator metadata only."""
        return book.search(query, limit)

    if book.examples:
        @server.tool(annotations=annotations)
        def search_examples(query: Annotated[str, Field(min_length=2, max_length=160)],
                            limit: Annotated[int, Field(ge=1, le=4)] = 3) -> dict:
            """Find selected local traffic demo locations on logs and replay. Returns file and line references, not source."""
            return book.search_examples(query, limit)

    return server


@dataclass(frozen=True)
class ApprovedScenario:
    scenario_id: str
    source: bytes
    sha256: str

    @classmethod
    def from_file(cls, scenario_id: str, path: Path, sha256: str) -> ApprovedScenario:
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", scenario_id):
            raise ValueError("Invalid scenario ID")
        with path.open("rb") as stream:
            source = stream.read(65537)
        if not source or len(source) > 65536 or hashlib.sha256(source).hexdigest() != sha256:
            raise ValueError(f"Source hash or size did not match for {scenario_id}")
        if noncombat_profile_errors(source.decode("utf-8")):
            raise ValueError(f"Source outside the approved non-combat profile: {scenario_id}")
        return cls(scenario_id, source, sha256)


@dataclass
class Run:
    run_id: str
    scenario_id: str
    source_sha256: str
    directory: Path
    state: str = "queued"
    started: bool = False
    exit_code: int | None = None
    elapsed_s: float | None = None
    completion_marker: bool = False
    task: asyncio.Task | None = None

    def status(self) -> dict:
        return {"run_id": self.run_id, "scenario_id": self.scenario_id, "source_sha256": self.source_sha256,
                "state": self.state, "process_started": self.started, "exit_code": self.exit_code,
                "elapsed_wall_s": self.elapsed_s, "simulation_complete_marker": self.completion_marker}


class Runtime:
    def __init__(self, executable: Path, run_root: Path, scenarios: list[ApprovedScenario], timeout: float):
        self.executable = executable.resolve(strict=True)
        self.run_root = run_root.resolve(strict=True)
        if not self.executable.is_file() or not self.run_root.is_dir() or not 0 < timeout <= 60:
            raise ValueError("Invalid runtime configuration")
        self.scenarios = {case.scenario_id: case for case in scenarios}
        if not self.scenarios or len(scenarios) != len(self.scenarios):
            raise ValueError("Specify distinct approved scenarios")
        self.timeout = timeout
        self.runs: dict[str, Run] = {}
        self.by_scenario: dict[str, Run] = {}

    async def start(self, scenario_id: str) -> dict:
        case = self.scenarios.get(scenario_id)
        if case is None:
            return {"error": "unknown_scenario"}
        if previous := self.by_scenario.get(scenario_id):
            return {**previous.status(), "reused": True}
        run_id = uuid4().hex
        directory = self.run_root / run_id
        directory.mkdir()
        (directory / "output").mkdir()
        (directory / "scenario.txt").write_bytes(case.source)
        run = Run(run_id, scenario_id, case.sha256, directory)
        self.runs[run_id] = run
        self.by_scenario[scenario_id] = run
        run.task = asyncio.create_task(self._run(run))
        return {**run.status(), "reused": False}

    async def _run(self, run: Run) -> None:
        start = time.monotonic()
        proc = None
        try:
            with (run.directory / EVIDENCE["stdout"]).open("xb") as output:
                proc = await asyncio.create_subprocess_exec(
                    str(self.executable), "scenario.txt", cwd=run.directory, stdout=output,
                    stderr=asyncio.subprocess.STDOUT, stdin=asyncio.subprocess.DEVNULL,
                )
                run.started = True
                run.state = "running"
                run.exit_code = await asyncio.wait_for(proc.wait(), self.timeout)
            run.state = "exited"
            raw = self._read(run, "stdout")
            if raw is not None:
                run.completion_marker = any(line.strip() == b"Simulation complete" for line in raw.splitlines())
        except TimeoutError:
            run.state = "timed_out"
        except asyncio.CancelledError:
            run.state = "cancelled"
            raise
        except OSError:
            run.state = "runtime_error" if run.started else "launch_failed"
        finally:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
                run.exit_code = proc.returncode
            run.elapsed_s = round(time.monotonic() - start, 4)
            (run.directory / "status.json").write_text(json.dumps(run.status(), indent=2), encoding="utf-8")

    def _read(self, run: Run, kind: EvidenceKind) -> bytes | None:
        path = (run.directory / EVIDENCE[kind]).resolve()
        if not path.is_relative_to(run.directory) or not path.is_file():
            return None
        with path.open("rb") as stream:
            raw = stream.read(MAX_EVIDENCE_BYTES + 1)
        return raw if 0 < len(raw) <= MAX_EVIDENCE_BYTES else None

    async def status(self, run_id: str, wait_seconds: int) -> dict:
        run = self.runs.get(run_id)
        if run is None:
            return {"error": "unknown_run_id"}
        if wait_seconds and run.task is not None:
            await asyncio.wait({run.task}, timeout=wait_seconds)
        return run.status()

    def evidence(self, run_id: str, kind: EvidenceKind, start_line: int, limit: int,
                 event_type: EventType | None = None) -> dict:
        run = self.runs.get(run_id)
        if run is None:
            return {"error": "unknown_run_id"}
        if event_type is not None and kind != "events":
            return {"error": "event_type_requires_events", "run_id": run_id}
        if run.task is not None and not run.task.done():
            return {"error": "run_not_finished", "run_id": run_id}
        try:
            raw = self._read(run, kind)
        except OSError:
            raw = None
        if raw is None:
            return {"error": "evidence_unavailable", "run_id": run_id, "kind": kind}
        lines = raw.decode("utf-8", errors="replace").splitlines()
        page = []
        matched_lines = 0
        next_line = None
        for number, line in enumerate(lines, 1):
            if event_type is not None:
                header = _EVENT_HEADER.match(line)
                if not header or header.group(1) != event_type:
                    continue
            matched_lines += 1
            if number < start_line:
                continue
            if len(page) < limit:
                page.append({"line": number, "text": line[:400], "truncated": len(line) > 400})
            elif next_line is None:
                next_line = number
        return {"run_id": run_id, "scenario_id": run.scenario_id, "kind": kind, "event_type": event_type,
                "sha256": hashlib.sha256(raw).hexdigest(), "total_lines": len(lines),
                "matched_lines": matched_lines, "lines": page, "next_line": next_line}

    async def close(self) -> None:
        tasks = [run.task for run in self.runs.values() if run.task is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


def _runtime_server(runtime: Runtime) -> FastMCP:
    @asynccontextmanager
    async def lifespan(_server: FastMCP):
        try:
            yield None
        finally:
            await runtime.close()

    server = FastMCP("afsim-runtime", lifespan=lifespan)

    @server.tool(annotations=READ_ONLY)
    def list_scenarios() -> dict:
        """List the host-approved scenario IDs and exact source hashes available to run, not observed metrics."""
        return {"scenarios": [{"scenario_id": case.scenario_id, "source_sha256": case.sha256}
                              for case in runtime.scenarios.values()]}

    @server.tool(annotations=ToolAnnotations(idempotentHint=True, destructiveHint=False, openWorldHint=False))
    async def start_simulation(scenario_id: ScenarioID) -> dict:
        """Start one real AFSIM process for an authorized registered non-combat scenario. Repeat returns the same run."""
        return await runtime.start(scenario_id)

    @server.tool(annotations=READ_ONLY)
    async def get_run_status(run_id: RunID, wait_seconds: Annotated[int, Field(ge=0, le=10)] = 0) -> dict:
        """Read process status by exact run ID. Wait optionally. Exited is not acceptance; also read the actual evidence."""
        return await runtime.status(run_id, wait_seconds)

    @server.tool(annotations=READ_ONLY)
    def read_run_evidence(run_id: RunID, kind: EvidenceKind, start_line: Annotated[int, Field(ge=1)] = 1,
                          limit: Annotated[int, Field(ge=1, le=24)] = 12, event_type: EventType | None = None) -> dict:
        """Page raw evidence by run ID. For events, optionally filter headers by exact event type.

        Cursors and line numbers refer to the unfiltered file. matched_lines counts raw matching
        lines (not distinct platforms or accepted events); sha256 always covers the full file.
        """
        return runtime.evidence(run_id, kind, start_line, limit, event_type)

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="service", required=True)
    docs = sub.add_parser("handbook")
    docs.add_argument("--docs-root", type=Path, required=True)
    docs.add_argument("--demos-root", type=Path, help="Enable curated local demo locator search")
    docs.add_argument("--reference-trace-root", type=Path, help="Opt in to sanitized JSONL traces under a local directory")
    afsim = sub.add_parser("runtime")
    afsim.add_argument("--mission", type=Path, required=True)
    afsim.add_argument("--run-root", type=Path, required=True)
    afsim.add_argument("--scenario", nargs=3, action="append", required=True, metavar=("ID", "FILE", "SHA256"))
    afsim.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    if args.service == "handbook":
        book = Handbook(args.docs_root, args.demos_root)
        if args.reference_trace_root is not None:
            book.trace = ReferenceTrace(args.reference_trace_root)
        _docs_server(book).run(transport="stdio")
    else:
        scenarios = [ApprovedScenario.from_file(key, Path(path), sha) for key, path, sha in args.scenario]
        _runtime_server(Runtime(args.mission, args.run_root, scenarios, args.timeout)).run(transport="stdio")


if __name__ == "__main__":
    main()
