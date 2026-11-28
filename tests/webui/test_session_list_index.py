from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

import nanobot.webui.session_list_index as session_list_index
from nanobot.cron.session_turns import CRON_HISTORY_META
from nanobot.session.manager import SessionManager


def test_webui_session_list_reuses_valid_index_without_scanning_files(
    tmp_path: Path,
    monkeypatch,
) -> None:
    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:indexed")
    session.add_message("user", "indexed preview")
    manager.save(session)

    assert list_webui_sessions(manager)[0]["preview"] == "indexed preview"

    def fail_scan(session_manager: SessionManager, path: Path) -> None:
        raise AssertionError(f"unexpected session file scan: {path}")

    monkeypatch.setattr(session_list_index, "_scan_session_row", fail_scan)

    rows = list_webui_sessions(manager)

    assert rows[0]["key"] == "websocket:indexed"
    assert rows[0]["preview"] == "indexed preview"


def test_webui_session_list_rescans_only_changed_file(tmp_path: Path, monkeypatch) -> None:
    manager = SessionManager(tmp_path)
    first = manager.get_or_create("websocket:first")
    first.add_message("user", "first")
    manager.save(first)
    second = manager.get_or_create("websocket:second")
    second.add_message("user", "second before")
    manager.save(second)

    assert {row["preview"] for row in list_webui_sessions(manager)} == {"first", "second before"}

    second.messages.clear()
    second.add_message("user", "second after")
    manager.save(second)

    original_scan = session_list_index._scan_session_row
    scanned: list[str] = []

    def record_scan(session_manager: SessionManager, path: Path) -> dict | None:
        scanned.append(path.name)
        return original_scan(session_manager, path)

    monkeypatch.setattr(session_list_index, "_scan_session_row", record_scan)

    rows = list_webui_sessions(manager)

    assert scanned == [manager._get_session_path("websocket:second").name]
    assert {row["preview"] for row in rows} == {"first", "second after"}


def test_webui_session_list_drops_deleted_index_rows(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:deleted")
    session.add_message("user", "gone")
    manager.save(session)

    assert list_webui_sessions(manager)[0]["key"] == "websocket:deleted"

    assert manager.delete_session("websocket:deleted") is True

    assert list_webui_sessions(manager) == []


def test_webui_session_list_skips_cron_internal_user_preview(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:cron-preview")
    session.add_message(
        "user",
        "Scheduled cron job triggered: 30s-test\n\nInternal reminder prompt",
        **{CRON_HISTORY_META: True},
    )
    session.add_message("assistant", "提醒已经到期。")
    manager.save(session)

    assert list_webui_sessions(manager)[0]["preview"] == "提醒已经到期。"


def list_webui_sessions(manager: SessionManager) -> list[dict]:
    return session_list_index.list_webui_sessions(manager)


def bound_session(manager, *, planning=False):
    session = manager.get_or_create(f"websocket:{uuid4()}")
    folder = f"scenarios/sessions/{session.key.split(':', 1)[1]}"
    if planning:
        handoff_id = str(uuid4())
        folder = f"scenarios/{handoff_id}"
        session.metadata["planning_source"] = {
            "plan_id": str(uuid4()), "revision": 3, "handoff_id": handoff_id,
            "coa_path": f"{folder}/coa.md", "output_dir": folder,
            "secret": "SOURCE-SECRET", "selected_task_ids": ["PRIVATE-SELECTION"],
        }
    session.metadata["session_artifacts"] = {
        "schema_version": 1, "output_dir": folder, "task_path": f"{folder}/task.md",
        "secret": "ARTIFACT-SECRET",
    }
    session.metadata["private"] = {"api_key": "METADATA-SECRET", "path": "C:/private/file"}
    session.add_message("user", "public preview")
    manager.save(session)
    return session


@pytest.mark.parametrize("planning", [False, True])
def test_task_binding_is_a_metadata_only_whitelist(tmp_path, monkeypatch, planning):
    manager = SessionManager(tmp_path)
    session = bound_session(manager, planning=planning)
    monkeypatch.setattr(manager, "_load", lambda *_: pytest.fail("full history load"))
    expected = {"has_artifacts": True}
    if planning:
        source = session.metadata["planning_source"]
        expected.update(plan_id=source["plan_id"], revision=3)
    row = list_webui_sessions(manager)[0]
    assert row["task_binding"] == expected
    cache = json.loads(session_list_index._index_path(manager.sessions_dir).read_text(encoding="utf-8"))
    encoded = json.dumps([row, cache])
    for private in ("SOURCE-SECRET", "ARTIFACT-SECRET", "METADATA-SECRET", "PRIVATE-SELECTION",
                    "C:/private/file", session.metadata["session_artifacts"]["output_dir"],
                    "planning_source", "session_artifacts"):
        assert private not in encoded
    assert list_webui_sessions(manager)[0]["task_binding"] == expected


@pytest.mark.parametrize("bad", ["path", "uuid", "plan", "revision", "bool_revision", "schema"])
def test_invalid_task_bindings_are_not_exposed(tmp_path, bad):
    manager = SessionManager(tmp_path)
    session = bound_session(manager, planning=True)
    source = session.metadata["planning_source"]
    artifacts = session.metadata["session_artifacts"]
    if bad == "path":
        source["coa_path"] = "../private.md"
    elif bad == "uuid":
        source["handoff_id"] = str(uuid4())
    elif bad == "plan":
        source["plan_id"] = "PRIVATE-INVALID-ID"
    elif bad == "revision":
        source["revision"] = 0
    elif bad == "bool_revision":
        source["revision"] = True
    else:
        artifacts["schema_version"] = 2
    manager.save(session)
    assert list_webui_sessions(manager)[0]["task_binding"] == {"has_artifacts": False}


def test_legacy_and_mismatched_plain_session_uuid_are_unbound(tmp_path):
    manager = SessionManager(tmp_path)
    legacy = manager.get_or_create("websocket:legacy")
    manager.save(legacy)
    session = bound_session(manager)
    session.metadata["session_artifacts"]["output_dir"] = f"scenarios/sessions/{uuid4()}"
    manager.save(session)
    assert all(row["task_binding"] == {"has_artifacts": False} for row in list_webui_sessions(manager))


def test_version_one_cache_rebuilds_even_when_signature_matches(tmp_path, monkeypatch):
    manager = SessionManager(tmp_path)
    session = bound_session(manager, planning=True)
    list_webui_sessions(manager)
    path = session_list_index._index_path(manager.sessions_dir)
    old = json.loads(path.read_text(encoding="utf-8"))
    old["version"] = 1
    old["sessions"][0].pop("task_binding")
    path.write_text(json.dumps(old), encoding="utf-8")
    scanned = []
    original = session_list_index._scan_session_row

    def scan(manager, path):
        scanned.append(path.name)
        return original(manager, path)

    monkeypatch.setattr(session_list_index, "_scan_session_row", scan)
    assert list_webui_sessions(manager)[0]["task_binding"]["revision"] == 3
    assert scanned == [manager._get_session_path(session.key).name]
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 2


def test_repair_and_scan_have_identical_limited_binding(tmp_path):
    manager = SessionManager(tmp_path)
    session = bound_session(manager, planning=True)
    expected = list_webui_sessions(manager)[0]["task_binding"]
    path = manager._get_session_path(session.key)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(lines[0] + "\n{broken record\n" + "\n".join(lines[1:]) + "\n", encoding="utf-8")
    repaired = list_webui_sessions(manager)[0]
    assert repaired["task_binding"] == expected
    assert "SECRET" not in json.dumps(repaired)
    assert session_list_index._indexed_row_for_session(session, path)["task_binding"] == expected


@pytest.mark.parametrize("target", ["row", "task_binding"])
def test_cache_binding_extra_fields_trigger_rescan(tmp_path, target):
    manager = SessionManager(tmp_path)
    bound_session(manager)
    list_webui_sessions(manager)
    path = session_list_index._index_path(manager.sessions_dir)
    data = json.loads(path.read_text(encoding="utf-8"))
    row = data["sessions"][0]
    (row if target == "row" else row["task_binding"])["secret"] = "CACHE-SECRET"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert list_webui_sessions(manager)[0]["task_binding"] == {"has_artifacts": True}
    assert "CACHE-SECRET" not in path.read_text(encoding="utf-8")
