"""Read-only, standalone local AFSIM discovery; never run discovered programs."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from pathlib import Path

ENV_NAMES = {
    "root": "AFSIM_ROOT",
    "docs": "AFSIM_DOCS",
    "mission": "AFSIM_MISSION_EXE",
    "mystic": "AFSIM_MYSTIC_EXE",
    "warlock": "AFSIM_WARLOCK_EXE",
}
BIN_DIRS = ("bin", ".", "swdev/BUILD/Release", "build/Release", "BUILD/Release", "bin/Release")
DOC_DIRS = ("documentation/html/docs", "documentation/html", "docs/html/docs", "docs/html",
            "documentation", "docs", ".")
MANUALS = (
    "user_manual/p1-3_primer_mystic.html",
    "user_manual/p1-2_primer_warlock.html",
    "event_pipe.html",
    "mystic_command_line.html",
    "warlock_command_line.html",
    "warlock_pref_network.html",
)
MAX_PATH_DIRS = 64
MAX_PATH_CHARS = 4096
MAX_MANUAL_BYTES = 131072
MAX_REPORT_CHARS = 65536


class DiscoveryError(ValueError):
    """A bounded, user-readable discovery failure."""


class JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise DiscoveryError(message[:500])


def _input(args: argparse.Namespace, key: str) -> tuple[str | None, str | None]:
    value = getattr(args, key)
    if value is not None:
        return value, f"cli:--{key}"
    name = ENV_NAMES[key]
    if name in os.environ:
        return os.environ[name], f"env:{name}"
    return None, None


def _local_path(value: str) -> Path:
    if not value.strip() or len(value) > MAX_PATH_CHARS or "\x00" in value:
        raise DiscoveryError("Path is empty, contains NUL, or exceeds the path length limit")
    if value.startswith(("//", "\\\\")) or re.match(r"^[a-zA-Z][\w+.-]*://", value):
        raise DiscoveryError("Only local filesystem paths are supported; no URLs or UNC shares")
    path = Path(value).resolve()
    if str(path).startswith(("//", "\\\\")):
        raise DiscoveryError("Resolved path is a network share; local paths are required")
    return path


def _explicit(args: argparse.Namespace, key: str, *, directory: bool = False) -> dict:
    value, source = _input(args, key)
    result = {"status": "missing", "source": source, "path": None, "candidates": []}
    if source is None:
        return result
    try:
        path = _local_path(value)
        valid = path.is_dir() if directory else path.is_file()
        if not valid:
            kind = "directory" if directory else "file"
            raise DiscoveryError(f"Explicit {key} path is not an existing {kind}")
        if not directory and path.name.lower() not in {key, f"{key}.exe"}:
            raise DiscoveryError(f"Explicit {key} file must be named {key} or {key}.exe")
        result.update(status="found", path=str(path),
                      candidates=[{"path": str(path), "sources": [source]}])
    except (OSError, ValueError, RuntimeError) as exc:
        result.update(status="error", error=_error_message(exc))
    return result


def _error_message(exc: Exception) -> str:
    # Do not echo OS diagnostics, arbitrary input, or unrelated environment values.
    if isinstance(exc, DiscoveryError):
        return str(exc)[:500]
    return f"Local path could not be inspected ({type(exc).__name__})"


def _candidates(locations: list[tuple[Path, str]]) -> list[dict]:
    unique: dict[str, dict] = {}
    for path, source in locations:
        path = _local_path(str(path))
        if not path.is_file():
            continue
        text = str(path)
        key = os.path.normcase(text)
        if key not in unique:
            unique[key] = {"path": text, "sources": []}
        if source not in unique[key]["sources"]:
            unique[key]["sources"].append(source)
    return sorted(unique.values(), key=lambda item: item["path"])


def _selection(candidates: list[dict], source: str | None, option: str) -> dict:
    status = "missing" if not candidates else "found" if len(candidates) == 1 else "ambiguous"
    result = {"status": status, "source": source, "candidates": candidates,
              "path": candidates[0]["path"] if len(candidates) == 1 else None}
    if status == "ambiguous":
        result["action_required"] = f"Select one candidate explicitly with --{option}"
    return result


def _path_dirs() -> tuple[list[Path], dict]:
    raw = os.environ.get("PATH", "")
    if len(raw) > MAX_REPORT_CHARS:
        raise DiscoveryError("PATH exceeds discovery limit; use explicit executable options")
    entries = raw.split(os.pathsep)
    if len(entries) > MAX_PATH_DIRS:
        raise DiscoveryError(f"PATH exceeds {MAX_PATH_DIRS} entries; use explicit executable options")
    directories = []
    skipped = 0
    for entry in entries:
        entry = entry.strip('"')
        # Never interpret an empty or relative PATH entry as implicit current-directory discovery.
        if not entry or not Path(entry).is_absolute():
            skipped += 1
            continue
        path = _local_path(entry)
        if path not in directories:
            directories.append(path)
    return directories, {"source": "env:PATH", "directory_count": len(directories),
                         "ignored_empty_or_relative_entries": skipped}


def _program(args: argparse.Namespace, name: str, root: dict) -> dict:
    result = _explicit(args, name)
    if result["source"] is not None:
        result["version_verified"] = False
        return result
    if root["status"] == "error":
        return {**result, "status": "error", "version_verified": False,
                "error": "Invalid explicit root; automatic discovery stopped"}
    try:
        candidates = []
        if root["path"]:
            candidates = _candidates([
                (Path(root["path"]) / subdir / filename, f"{root['source']}:{subdir}")
                for subdir in BIN_DIRS for filename in (name, f"{name}.exe")
            ])
        if candidates:
            result = _selection(candidates, "root", name)
            result["search"] = {"tier": "root", "known_subdirectories": list(BIN_DIRS),
                                "path_fallback_used": False}
        else:
            directories, info = _path_dirs()
            candidates = _candidates([
                (directory / filename, "env:PATH")
                for directory in directories for filename in (name, f"{name}.exe")
            ])
            result = _selection(candidates, "env:PATH", name)
            result["search"] = {"tier": "PATH", **info, "path_fallback_used": True}
    except (OSError, ValueError, RuntimeError) as exc:
        result = {**result, "status": "error", "error": _error_message(exc)}
    result["version_verified"] = False
    return result


def _manual_info(base: Path) -> tuple[list[dict], list[str]]:
    found, missing = [], []
    for relative in MANUALS:
        path = _local_path(str(base / relative))
        if not path.is_file():
            missing.append(relative)
            continue
        with path.open("rb") as handle:
            text = handle.read(MAX_MANUAL_BYTES).decode("utf-8", errors="replace")
        title = re.search(r"<title\b[^>]*>(.*?)</title>", text, re.IGNORECASE | re.DOTALL)
        match = re.search(r"\bAFSIM\s+(\d+\.\d+(?:\.\d+)?(?:[-+][\w.]+)?)\s+Documentation\b",
                          html.unescape(title[1]) if title else "", re.IGNORECASE)
        found.append({"relative_path": relative, "path": str(path),
                      "manual_version": match[1] if match else None,
                      "version_source": "html:title" if match else "unknown"})
    return found, missing


def _documentation(args: argparse.Namespace, root: dict) -> dict:
    result = _explicit(args, "docs", directory=True)
    try:
        if result["source"] is None:
            if root["status"] == "error":
                return {**result, "status": "error", "complete": False, "manuals": [],
                        "error": "Invalid explicit root; documentation discovery stopped"}
            candidates = []
            if root["path"]:
                for subdir in DOC_DIRS:
                    base = _local_path(str(Path(root["path"]) / subdir))
                    if base.is_dir() and any(_local_path(str(base / item)).is_file() for item in MANUALS):
                        text = str(base)
                        if not any(item["path"] == text for item in candidates):
                            candidates.append({"path": text, "sources": [f"{root['source']}:{subdir}"]})
            result = _selection(candidates, "root" if root["path"] else None, "docs")
        inventories = []
        for candidate in result["candidates"]:
            manuals, missing = _manual_info(Path(candidate["path"]))
            inventories.append({"path": candidate["path"], "manuals": manuals,
                                "missing_manuals": missing})
        result["inventories"] = inventories
        selected = inventories[0] if result["status"] == "found" else None
        result["manuals"] = selected["manuals"] if selected else []
        result["missing_manuals"] = selected["missing_manuals"] if selected else list(MANUALS)
        if selected and not selected["manuals"]:
            result.update(status="error", path=None,
                          error="Explicit docs directory contains no supported manual pages; use --docs for the manual root")
        versions = sorted({item["manual_version"] for inventory in inventories
                           for item in inventory["manuals"] if item["manual_version"]})
        result["manual_versions"] = versions
        result["manual_version"] = versions[0] if len(versions) == 1 else None
        result["manual_version_status"] = "unknown" if not versions else "found" if len(versions) == 1 else "ambiguous"
        result["complete"] = result["status"] == "found" and not result["missing_manuals"]
    except (OSError, ValueError, RuntimeError) as exc:
        result.update(status="error", path=None, complete=False, manuals=[],
                      error=_error_message(exc))
    return result


def discover(args: argparse.Namespace) -> dict:
    root = _explicit(args, "root", directory=True)
    programs = {name: _program(args, name, root) for name in ("mission", "mystic", "warlock")}
    docs = _documentation(args, root)
    statuses = [root["status"], docs["status"], *(item["status"] for item in programs.values())]
    all_found = all(item["status"] == "found" for item in programs.values()) and docs["complete"]
    if "error" in statuses:
        status = "error"
    elif "ambiguous" in statuses:
        status = "ambiguous"
    elif all_found:
        status = "found"
    elif any(item["status"] == "found" for item in [docs, *programs.values()]):
        status = "partial"
    else:
        status = "missing"
    return {"status": status, "all_found": all_found and status == "found",
            "runtime_versions_verified": False, "root": root, "programs": programs, "docs": docs,
            "policy": "CLI > named AFSIM environment variable > bounded root candidates > PATH fallback; no execution"}


def main(argv: list[str] | None = None) -> int:
    parser = JsonArgumentParser(description=__doc__, allow_abbrev=False)
    for key, env_name in ENV_NAMES.items():
        parser.add_argument(f"--{key}", metavar="PATH", help=f"Explicit local path; overrides {env_name}")
    try:
        report = discover(parser.parse_args(argv))
    except (OSError, ValueError, RuntimeError) as exc:
        report = {"status": "error", "all_found": False, "runtime_versions_verified": False,
                  "error": _error_message(exc)}
    # ASCII escapes keep redirected Windows stdout valid JSON for Unicode paths too.
    output = json.dumps(report, ensure_ascii=True, indent=2)
    if len(output) > MAX_REPORT_CHARS:
        report = {"status": "error", "all_found": False, "runtime_versions_verified": False,
                  "error": "Report exceeds discovery limit; use explicit --mission/--mystic/--warlock/--docs paths"}
        output = json.dumps(report, indent=2)
    print(output)
    return 0 if report["status"] == "found" else 2 if report["status"] == "error" else 1


if __name__ == "__main__":
    sys.exit(main())
