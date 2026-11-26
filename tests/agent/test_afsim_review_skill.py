"""Focused regression coverage for the opt-in AFSIM review skill and local discovery."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from nanobot.agent.skills import SkillsLoader

REPO = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO / "nanobot" / "skills" / "afsim-review"
SCRIPT = SKILL_DIR / "scripts" / "discover_afsim.py"
ENV_NAMES = ("AFSIM_ROOT", "AFSIM_DOCS", "AFSIM_MISSION_EXE", "AFSIM_MYSTIC_EXE", "AFSIM_WARLOCK_EXE")


def _directory(path: Path) -> Path:
    """Verify each parent before creating fixture directories, without disk-wide searches."""
    if not path.is_dir():
        _directory(path.parent)
        assert path.parent.is_dir()
        path.mkdir()
    return path


def _file(path: Path, content: str = "sentinel: not a real executable\n") -> Path:
    _directory(path.parent)
    assert path.parent.is_dir()
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def discovery(monkeypatch: pytest.MonkeyPatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", "")
    spec = importlib.util.spec_from_file_location("afsim_review_discovery", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _discover(module, **options) -> dict:
    args = argparse.Namespace(**{key: None for key in module.ENV_NAMES})
    for key, value in options.items():
        setattr(args, key, str(value))
    return module.discover(args)


def _programs(root: Path, subdir: str = "bin", suffix: str = ".exe") -> dict[str, Path]:
    return {name: _file(root / subdir / f"{name}{suffix}")
            for name in ("mission", "mystic", "warlock")}


def _manuals(module, root: Path, version: str = "2.9.0", *, complete: bool = True) -> Path:
    base = _directory(root / "documentation" / "html" / "docs")
    for relative in module.MANUALS if complete else module.MANUALS[:1]:
        _file(base / relative, f"<title>Manual &#8212; AFSIM {version} Documentation</title>")
    return base


def _cli(script: Path, cwd: Path, *arguments: str) -> subprocess.CompletedProcess:
    assert cwd.is_dir()
    return subprocess.run([sys.executable, "-B", "-I", str(script), *arguments], cwd=cwd,
                          capture_output=True, encoding="utf-8", timeout=20, check=False)


def test_builtin_loader_discovery_summary_and_opt_in(tmp_path: Path) -> None:
    loader = SkillsLoader(tmp_path)
    entry = next(item for item in loader.list_skills() if item["name"] == "afsim-review")
    assert entry["source"] == "builtin"
    assert Path(entry["path"]) == SKILL_DIR / "SKILL.md"
    summary = loader.build_skills_summary()
    line = next(line for line in summary.splitlines() if "**afsim-review**" in line)
    assert "mission" in line and "Mystic" in line and "Warlock" in line
    assert "unavailable" not in line
    assert "afsim-review" not in loader.get_always_skills()
    assert loader.get_skill_requirements("afsim-review") == {
        "bins": [], "env": [], "missing_bins": [], "missing_env": [],
    }
    content = loader.load_skills_for_context(["afsim-review"])
    assert "references/mystic.md" in content and "references/warlock.md" in content
    assert "metadata:" not in content


def test_workspace_can_shadow_builtin_without_loader_changes(tmp_path: Path) -> None:
    local = _file(tmp_path / "skills" / "afsim-review" / "SKILL.md",
                  "---\nname: afsim-review\ndescription: Local override\n---\nLocal body\n")
    loader = SkillsLoader(tmp_path)
    entry = next(item for item in loader.list_skills() if item["name"] == "afsim-review")
    assert entry["source"] == "workspace" and Path(entry["path"]) == local
    assert loader.load_skill("afsim-review").endswith("Local body\n")


def test_skill_yaml_and_resource_contract() -> None:
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    frontmatter = re.match(r"\A---\n(.*?)\n---\n", text, re.DOTALL)
    assert frontmatter
    data = yaml.safe_load(frontmatter[1])
    assert data["name"] == SKILL_DIR.name == "afsim-review"
    assert re.fullmatch(r"[a-z0-9-]+", data["name"])
    assert isinstance(data["description"], str) and len(data["description"]) <= 1024
    assert "\n" not in data["description"]
    for key in ("name", "description"):
        assert re.search(rf"(?m)^{key}: [^\n]+$", frontmatter[1])
    assert data["metadata"]["nanobot"] == {"always": False, "requires": {}}
    assert len(text[frontmatter.end():].splitlines()) < 500
    expected = {"SKILL.md", "references/mystic.md", "references/warlock.md",
                "scripts/discover_afsim.py"}
    actual = {path.relative_to(SKILL_DIR).as_posix() for path in SKILL_DIR.rglob("*")
              if path.is_file() and not any(part.startswith(".") or part == "__pycache__"
                                            for part in path.relative_to(SKILL_DIR).parts)}
    assert actual == expected
    for relative in expected:
        assert "TODO:" not in (SKILL_DIR / relative).read_text(encoding="utf-8")


def test_skill_preserves_generation_and_evidence_boundaries() -> None:
    skill = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    for required in ("ir_compile", "llm_direct", "llm_from_ir", "generation_mode",
                     "runtime_validate=true", "AFSIM_MISSION_EXE", "blocked", "manual_only",
                     ".evt", ".aer", "patch", "exec/workspace/sandbox", "只读", "默认"):
        assert required in skill
    mystic = (SKILL_DIR / "references" / "mystic.md").read_text(encoding="utf-8")
    warlock = (SKILL_DIR / "references" / "warlock.md").read_text(encoding="utf-8")
    for required in ("event_pipe", "end_event_pipe", "use_preset default", "覆盖",
                     "Resume", "Jump to Time", "Time Slider", "Reverse/Restart", "首次加载暂停"):
        assert required in mystic
    for required in ("-fs", "-permission_file", "-cf", "-icf", "-console", "-ups", "-minimized",
                     "不由 DIS/XIO", "--connect", "--replay", "manual_only"):
        assert required in warlock
    for reference in (mystic, warlock):
        assert "AFSIM 2.9.0 Documentation" in reference
        assert "scripts/discover_afsim.py" in reference
        assert "运行版本" in reference


def test_no_machine_paths_or_nonstandard_dependencies() -> None:
    for path in (SKILL_DIR / "SKILL.md", *SKILL_DIR.glob("references/*.md"), SCRIPT):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"[A-Za-z]:[\\/]", text)
        assert not re.search(r"/(?:home|Users|usr|opt|mnt)/", text)
        assert not re.search(r"https?://\S+|\b\d{1,3}(?:\.\d{1,3}){3}\b", text)
        assert "12v12" not in text
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    imports = {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imports |= {alias.name.split(".")[0] for node in ast.walk(tree)
                if isinstance(node, ast.Import) for alias in node.names}
    assert imports <= {"__future__", "argparse", "html", "json", "os", "re", "sys", "pathlib"}
    assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and node.func.attr in {"system", "startfile", "spawn", "exec", "write_text",
                                         "write_bytes", "mkdir", "rglob", "glob", "iterdir", "walk"}
                   for node in ast.walk(tree))


def test_cli_help_only_runs_python_script(discovery, tmp_path: Path) -> None:
    process = _cli(SCRIPT, tmp_path, "--help")
    assert process.returncode == 0 and not process.stderr
    for option in ("--root", "--docs", "--mission", "--mystic", "--warlock"):
        assert option in process.stdout
    assert "never run discovered programs" in process.stdout


@pytest.mark.parametrize("subdir", ["bin", ".", "swdev/BUILD/Release", "build/Release", "BUILD/Release"])
def test_explicit_root_complete_and_known_layouts(discovery, tmp_path: Path, subdir: str) -> None:
    root = _directory(tmp_path / "安装 根 with spaces")
    programs = _programs(root, subdir)
    docs = _manuals(discovery, root)
    report = _discover(discovery, root=root)
    assert report["status"] == "found" and report["all_found"]
    assert report["root"]["source"] == "cli:--root"
    assert report["docs"]["path"] == str(docs.resolve())
    assert report["docs"]["manual_version"] == "2.9.0"
    assert report["docs"]["complete"] and not report["docs"]["missing_manuals"]
    assert not report["runtime_versions_verified"]
    for name, path in programs.items():
        item = report["programs"][name]
        assert item["path"] == str(path.resolve())
        assert len(item["candidates"]) == 1 and not item["version_verified"]
        sources = item["candidates"][0]["sources"]
        assert f"cli:--root:{subdir}" in sources
        assert all(source.startswith("cli:--root:") for source in sources)
        assert not item["search"]["path_fallback_used"]


def test_environment_root_and_explicit_override(discovery, tmp_path: Path, monkeypatch) -> None:
    original = _directory(tmp_path / "original")
    changed = _directory(tmp_path / "changed")
    _programs(original)
    _programs(changed)
    monkeypatch.setenv("AFSIM_ROOT", str(original))
    assert _discover(discovery)["root"]["source"] == "env:AFSIM_ROOT"
    assert _discover(discovery)["programs"]["mission"]["path"] == str(original / "bin" / "mission.exe")
    report = _discover(discovery, root=changed)
    assert report["programs"]["mission"]["path"] == str(changed / "bin" / "mission.exe")
    assert report["root"]["source"] == "cli:--root"


@pytest.mark.parametrize("key", ["docs", "mission", "mystic", "warlock"])
def test_named_environment_and_cli_precedence(discovery, tmp_path: Path, monkeypatch, key: str) -> None:
    if key == "docs":
        first = _manuals(discovery, tmp_path / "first")
        second = _manuals(discovery, tmp_path / "second", "3.1.0")
    else:
        first = _file(tmp_path / "first" / f"{key}.exe")
        second = _file(tmp_path / "second" / f"{key}.exe")
    monkeypatch.setenv(discovery.ENV_NAMES[key], str(first))
    env_report = _discover(discovery)
    env_item = env_report["docs"] if key == "docs" else env_report["programs"][key]
    assert env_item["path"] == str(first) and env_item["source"] == f"env:{discovery.ENV_NAMES[key]}"
    report = _discover(discovery, **{key: second})
    item = report["docs"] if key == "docs" else report["programs"][key]
    assert item["path"] == str(second) and item["source"] == f"cli:--{key}"


def test_path_discovery_without_root_and_root_precedence(discovery, tmp_path: Path, monkeypatch) -> None:
    path_dir = _directory(tmp_path / "path 工具")
    paths = _programs(path_dir, ".", "")
    monkeypatch.setenv("PATH", str(path_dir))
    report = _discover(discovery)
    assert report["status"] == "partial" and not report["all_found"]
    assert report["root"]["status"] == report["docs"]["status"] == "missing"
    for name, path in paths.items():
        assert report["programs"][name]["path"] == str(path)
        assert report["programs"][name]["source"] == "env:PATH"
    root = _directory(tmp_path / "root")
    root_programs = _programs(root)
    assert _discover(discovery, root=root)["programs"]["mission"]["path"] == str(root_programs["mission"])


def test_path_fallback_for_only_missing_root_programs(discovery, tmp_path: Path, monkeypatch) -> None:
    root = _directory(tmp_path / "root")
    mission = _file(root / "bin" / "mission.exe")
    path_dir = _directory(tmp_path / "path")
    mystic = _file(path_dir / "mystic.exe")
    monkeypatch.setenv("PATH", str(path_dir))
    report = _discover(discovery, root=root)
    assert report["status"] == "partial" and not report["all_found"]
    assert report["programs"]["mission"]["path"] == str(mission)
    assert report["programs"]["mystic"]["path"] == str(mystic)
    assert report["programs"]["warlock"]["status"] == "missing"


def test_partial_manual_inventory_and_unknown_version(discovery, tmp_path: Path) -> None:
    _programs(tmp_path)
    base = _manuals(discovery, tmp_path, complete=False)
    _file(base / discovery.MANUALS[0], "<title>Manual without a declared version</title>")
    report = _discover(discovery, root=tmp_path)
    docs = report["docs"]
    assert report["status"] == "partial" and not report["all_found"]
    assert len(docs["manuals"]) == 1 and len(docs["missing_manuals"]) == 5
    assert docs["manual_version"] is None and docs["manual_version_status"] == "unknown"
    assert docs["manuals"][0]["version_source"] == "unknown"


def test_mixed_manual_versions_are_not_reported_as_single_version(discovery, tmp_path: Path) -> None:
    base = _manuals(discovery, tmp_path)
    _file(base / discovery.MANUALS[0], "<title>AFSIM 3.0.0 Documentation</title>")
    docs = _discover(discovery, docs=base)["docs"]
    assert docs["manual_versions"] == ["2.9.0", "3.0.0"]
    assert docs["manual_version"] is None and docs["manual_version_status"] == "ambiguous"


@pytest.mark.parametrize("key", ["root", "docs", "mission", "mystic", "warlock"])
@pytest.mark.parametrize("from_environment", [False, True])
def test_explicit_invalid_paths_never_fallback(discovery, tmp_path: Path, monkeypatch,
                                              key: str, from_environment: bool) -> None:
    root = _directory(tmp_path / "valid")
    _programs(root)
    _manuals(discovery, root)
    monkeypatch.setenv("PATH", str(root / "bin"))
    missing = tmp_path / "does not exist"
    options = {"root": root}
    if from_environment:
        monkeypatch.setenv(discovery.ENV_NAMES[key], str(missing))
        options.pop(key, None)
    else:
        options[key] = missing
    report = _discover(discovery, **options)
    item = report[key] if key in {"root", "docs"} else report["programs"][key]
    assert report["status"] == "error" and not report["all_found"]
    assert item["status"] == "error" and item["path"] is None
    assert item["candidates"] == [] and item["error"]
    if key == "root":
        assert all(program["status"] == "error" for program in report["programs"].values())


def test_empty_environment_is_explicit_error_not_fallback(discovery, tmp_path: Path, monkeypatch) -> None:
    _programs(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv("AFSIM_MISSION_EXE", "")
    item = _discover(discovery)["programs"]["mission"]
    assert item["status"] == "error" and item["source"] == "env:AFSIM_MISSION_EXE"


def test_explicit_wrong_kind_name_and_empty_docs(discovery, tmp_path: Path) -> None:
    file = _file(tmp_path / "not_mission.txt")
    assert _discover(discovery, root=file)["root"]["status"] == "error"
    assert _discover(discovery, mission=tmp_path)["programs"]["mission"]["status"] == "error"
    assert _discover(discovery, mission=file)["programs"]["mission"]["status"] == "error"
    assert _discover(discovery, docs=tmp_path)["docs"]["status"] == "error"


def test_root_ambiguity_lists_every_candidate_and_requires_selection(discovery, tmp_path: Path) -> None:
    first = _file(tmp_path / "bin" / "mission.exe")
    second = _file(tmp_path / "build" / "Release" / "mission.exe")
    third = _file(tmp_path / "bin" / "mission")
    item = _discover(discovery, root=tmp_path)["programs"]["mission"]
    assert item["status"] == "ambiguous" and item["path"] is None
    assert {candidate["path"] for candidate in item["candidates"]} == {str(first), str(second), str(third)}
    assert "--mission" in item["action_required"]
    assert _discover(discovery, root=tmp_path, mission=second)["programs"]["mission"]["path"] == str(second)


def test_path_ambiguity_and_duplicate_path_deduplication(discovery, tmp_path: Path, monkeypatch) -> None:
    first = _file(tmp_path / "first" / "warlock.exe")
    second = _file(tmp_path / "second" / "warlock.exe")
    monkeypatch.setenv("PATH", os.pathsep.join([str(first.parent), str(second.parent), str(first.parent)]))
    item = _discover(discovery)["programs"]["warlock"]
    assert item["status"] == "ambiguous" and item["path"] is None
    assert len(item["candidates"]) == 2 and "--warlock" in item["action_required"]


def test_docs_ambiguity_keeps_all_manual_paths(discovery, tmp_path: Path) -> None:
    first = _manuals(discovery, tmp_path)
    second = _directory(tmp_path / "docs")
    _file(second / discovery.MANUALS[0], "<title>AFSIM 3.2.0 Documentation</title>")
    docs = _discover(discovery, root=tmp_path)["docs"]
    assert docs["status"] == "ambiguous" and docs["path"] is None
    assert {inventory["path"] for inventory in docs["inventories"]} == {str(first), str(second)}
    assert "--docs" in docs["action_required"]
    assert _discover(discovery, root=tmp_path, docs=first)["docs"]["path"] == str(first)


def test_no_root_never_scans_cwd_script_location_or_unrelated_subtrees(discovery, tmp_path: Path,
                                                                    monkeypatch) -> None:
    _programs(tmp_path, ".")
    _programs(tmp_path / "unrelated" / "deep")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", "unrelated"]))
    def forbidden_scan(*args, **kwargs):
        pytest.fail("Discovery attempted a directory scan")
    for method in ("rglob", "glob", "iterdir"):
        monkeypatch.setattr(Path, method, forbidden_scan)
    report = _discover(discovery)
    assert report["status"] == "missing"
    assert all(item["candidates"] == [] for item in report["programs"].values())
    assert _discover(discovery, root=tmp_path)["programs"]["mission"]["status"] == "found"


def test_unknown_subdirectory_not_searched(discovery, tmp_path: Path) -> None:
    _programs(tmp_path, "arbitrary/deep/bin")
    assert _discover(discovery, root=tmp_path)["status"] == "missing"


def test_copy_script_and_relocate_installation(discovery, tmp_path: Path) -> None:
    root = _directory(tmp_path / "初始 安装")
    _programs(root)
    _manuals(discovery, root)
    copied = tmp_path / "standalone Unicode 独立" / "discover.py"
    _directory(copied.parent)
    assert copied.parent.is_dir()
    shutil.copyfile(SCRIPT, copied)
    first = _cli(copied, tmp_path, "--root", str(root))
    assert first.returncode == 0 and not first.stderr
    assert json.loads(first.stdout)["all_found"]
    relocated = tmp_path / "relocated 安装"
    assert relocated.parent.is_dir()
    root.rename(relocated)
    second = _cli(copied, tmp_path, "--root", str(relocated))
    report = json.loads(second.stdout)
    assert second.returncode == 0 and report["all_found"]
    assert report["programs"]["mission"]["path"] == str(relocated / "bin" / "mission.exe")


def test_cli_json_exit_codes_and_no_tracebacks(discovery, tmp_path: Path) -> None:
    missing = _cli(SCRIPT, tmp_path)
    assert missing.returncode == 1 and json.loads(missing.stdout)["status"] == "missing"
    partial_root = _directory(tmp_path / "partial")
    _file(partial_root / "bin" / "mission.exe")
    partial = _cli(SCRIPT, tmp_path, "--root", str(partial_root))
    assert partial.returncode == 1 and json.loads(partial.stdout)["status"] == "partial"
    for arguments in (("--root", str(tmp_path / "missing")), ("--root",), ("--unknown",)):
        error = _cli(SCRIPT, tmp_path, *arguments)
        assert error.returncode == 2 and json.loads(error.stdout)["status"] == "error"
        assert not error.stderr and "Traceback" not in error.stdout


def test_bad_local_path_and_bounded_path_errors(discovery, tmp_path: Path, monkeypatch, capsys) -> None:
    for value in ("", "\x00bad", "x" * (discovery.MAX_PATH_CHARS + 1),
                  "https://invalid.example/mission.exe", "\\\\server\\share\\mission.exe"):
        assert discovery.main(["--mission", value]) == 2
        captured = capsys.readouterr()
        assert json.loads(captured.out)["status"] == "error" and not captured.err
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path)] * (discovery.MAX_PATH_DIRS + 1)))
    report = _discover(discovery)
    assert report["status"] == "error" and not report["all_found"]
    assert all("explicit" in item["error"] for item in report["programs"].values())


def test_manual_read_and_stdout_are_bounded(discovery, tmp_path: Path, monkeypatch, capsys) -> None:
    base = _manuals(discovery, tmp_path, complete=False)
    _file(base / discovery.MANUALS[0], "x" * discovery.MAX_MANUAL_BYTES
          + "<title>AFSIM 9.9.9 Documentation</title>")
    assert _discover(discovery, docs=base)["docs"]["manual_version"] is None
    monkeypatch.setattr(discovery, "MAX_REPORT_CHARS", 500)
    assert discovery.main(["--docs", str(base)]) == 2
    output = capsys.readouterr().out
    assert len(output) <= 500 and "exceeds discovery limit" in json.loads(output)["error"]


def test_discovery_does_not_run_sentinel_programs_or_write(discovery, tmp_path: Path, monkeypatch) -> None:
    marker = tmp_path / "sentinel_was_run"
    sentinel = f"from pathlib import Path\nPath({str(marker)!r}).write_text('EXECUTED')\n"
    paths = _programs(tmp_path)
    for path in paths.values():
        _file(path, sentinel)
    _manuals(discovery, tmp_path)
    def forbidden_operation(*args, **kwargs):
        pytest.fail("Read-only discovery attempted execution or a write")
    monkeypatch.setattr(subprocess, "run", forbidden_operation)
    monkeypatch.setattr(subprocess, "Popen", forbidden_operation)
    monkeypatch.setattr(os, "system", forbidden_operation)
    if hasattr(os, "startfile"):
        monkeypatch.setattr(os, "startfile", forbidden_operation)
    monkeypatch.setattr(Path, "write_text", forbidden_operation)
    monkeypatch.setattr(Path, "write_bytes", forbidden_operation)
    monkeypatch.setattr(Path, "mkdir", forbidden_operation)
    assert _discover(discovery, root=tmp_path)["all_found"]
    assert not marker.exists()


def test_cli_never_runs_sentinels_or_prints_unrelated_env(discovery, tmp_path: Path, monkeypatch) -> None:
    marker = tmp_path / "sentinel_was_run"
    paths = _programs(tmp_path)
    sentinel = f"from pathlib import Path\nPath({str(marker)!r}).write_text('EXECUTED')\n"
    for path in paths.values():
        _file(path, sentinel)
    _manuals(discovery, tmp_path)
    monkeypatch.setenv("UNRELATED_DISCOVERY_TEST_VALUE", "DO_NOT_DISCLOSE_SENTINEL")
    process = _cli(SCRIPT, tmp_path, "--root", str(tmp_path))
    assert process.returncode == 0 and not marker.exists() and not process.stderr
    assert json.loads(process.stdout)["runtime_versions_verified"] is False
    assert "UNRELATED_DISCOVERY_TEST_VALUE" not in process.stdout
    assert "DO_NOT_DISCLOSE_SENTINEL" not in process.stdout
