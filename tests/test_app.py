from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, NotFoundError
from starlette.datastructures import Headers, UploadFile

import app as app_module
import backend.jobs as jobs_module
from app import app
from backend.config import MAX_FILES, MAX_FILE_SIZE, STARTUP_STALE_SECONDS
from backend.jobs import JobStore
from backend.openai_service import (
    OpenAIService,
    RemoteFile,
    RemoteSnapshot,
    classify_openai_error,
    sanitize_filename,
)


class FakeOpenAIService:
    def __init__(self):
        self.session_creations = 0
        self.session_create_requests: list[dict[str, object]] = []
        self.submissions: list[tuple[str, str, str]] = []
        self.uploads: list[dict[str, object]] = []
        self.deleted_files: list[str] = []
        self.snapshot = RemoteSnapshot(
            status="running",
            has_turn=True,
            remote_session_status="in_progress",
            remote_turn_status="in_progress",
        )
        self.submit_error: Exception | None = None
        self.create_error: Exception | None = None
        self.find_error: Exception | None = None
        self.recovered_session_id: str | None = None
        self.find_calls = 0
        self.inspect_error: Exception | None = None
        self.inspected_session_ids: list[str] = []
        self.delete_error: Exception | None = None
        self.store: JobStore | None = None

    def upload_file(self, upload, index: int) -> RemoteFile:
        upload.file.seek(0)
        body = upload.file.read()
        upload.file.seek(0)
        safe_name = sanitize_filename(upload.filename, index)
        self.uploads.append(
            {
                "filename": upload.filename,
                "content_type": upload.content_type,
                "size": upload.size,
                "body": body,
                "safe_name": safe_name,
            }
        )
        return RemoteFile(
            file_id=f"file-{index}",
            workspace_path=f"/workspace/input/{safe_name}",
        )

    def create_session(self, **kwargs) -> str:
        self.session_creations += 1
        self.session_create_requests.append(kwargs)
        if self.create_error:
            raise self.create_error
        return f"sess-{self.session_creations}"

    def find_session(self, _job_id: str) -> str | None:
        self.find_calls += 1
        if self.find_error:
            raise self.find_error
        return self.recovered_session_id

    def submit_initial_input(
        self, *, session_id: str, task_input: str, idempotency_key: str
    ) -> None:
        self.submissions.append((session_id, task_input, idempotency_key))
        if self.submit_error:
            raise self.submit_error

    def inspect_session(self, session_id: str) -> RemoteSnapshot:
        self.inspected_session_ids.append(session_id)
        if self.inspect_error:
            raise self.inspect_error
        return self.snapshot

    def delete_file(self, file_id: str) -> None:
        if self.store:
            records = self.store.recent()
            assert records
            if records[0].get("status") == "completed":
                assert records[0].get("result"), "result must be saved first"
            if records[0].get("status") in {"failed", "cancelled"}:
                assert records[0].get("last_error"), "terminal error must be saved first"
        if self.delete_error:
            raise self.delete_error
        self.deleted_files.append(file_id)


class AppClient:
    """Small synchronous facade over HTTPX's in-process async ASGI transport."""

    def __init__(self, application):
        self.application = application

    def request(self, method: str, path: str, **kwargs):
        async def send():
            transport = httpx.ASGITransport(app=self.application)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                return await client.request(method, path, **kwargs)

        return asyncio.run(send())

    def get(self, path: str, **kwargs):
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs):
        return self.request("POST", path, **kwargs)


@pytest.fixture
def test_app(tmp_path: Path, monkeypatch):
    store = JobStore(tmp_path / "jobs")
    service = FakeOpenAIService()
    service.store = store
    app.state.job_store = store
    app.state.openai_service = service

    async def inline_call(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(app_module, "run_in_threadpool", inline_call)
    yield AppClient(app), store, service


def valid_form(**overrides):
    form = {
        "prompt": "Compare the approaches.",
        "model": "gpt-6.1-sol",
        "effort": "medium",
        "agent_count": "5",
        "job_id": str(uuid4()),
    }
    form.update(overrides)
    return form


def start_job(client: AppClient, **overrides):
    return client.post("/run", data=valid_form(**overrides))


def start_uncertain_job(client: TestClient, service: FakeOpenAIService) -> str:
    service.create_error = connection_error()
    response = start_job(client)
    assert response.status_code == 503
    assert response.json()["status"] == "connection_error"
    return response.json()["job_id"]


def connection_error() -> APIConnectionError:
    return APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))


def status_error(status_code: int) -> APIStatusError:
    request = httpx.Request("POST", "https://api.openai.com")
    response = httpx.Response(status_code, request=request)
    return APIStatusError("OpenAI request failed", response=response, body=None)


def not_found_error(message: str = "Session not found") -> NotFoundError:
    request = httpx.Request("GET", "https://api.openai.com/v1/agents/sessions/missing")
    response = httpx.Response(404, request=request)
    return NotFoundError(message, response=response, body=None)


def test_root_serves_existing_ui(test_app):
    client, _, _ = test_app
    response = client.get("/")
    assert response.status_code == 200
    assert "SMAC" in response.text
    assert "model-select" in response.text


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"prompt": "   "}, "prompt"),
        ({"model": "not-a-model"}, "model"),
        ({"model": "gpt-6-astra", "effort": "none"}, "effort"),
        ({"agent_count": "1"}, "Agent count"),
        ({"agent_count": "11"}, "Agent count"),
        ({"agent_count": "many"}, "Agent count"),
    ],
)
def test_run_validates_browser_input(test_app, overrides, message):
    client, _, service = test_app
    response = start_job(client, **overrides)
    assert response.status_code == 400
    assert message.lower() in response.json()["error"].lower()
    assert service.session_creations == 0


def test_run_without_files_returns_durable_job(test_app):
    client, store, service = test_app
    response = start_job(client)
    assert response.status_code == 202
    payload = response.json()
    assert payload["status"] == "running"
    assert payload["attachment_count"] == 0
    assert payload["agent_count"] == 5

    saved = store.get(payload["job_id"])
    assert saved["session_id"] == "sess-1"
    assert saved["submission_state"] == "accepted"
    assert "pending_input" not in saved
    assert saved["temporary_openai_file_ids"] == []
    assert saved["workspace_paths"] == []
    assert service.uploads == []
    assert service.session_create_requests[0]["files"] == []
    assert service.submissions[0][1] == "Compare the approaches."
    assert len(service.submissions) == 1


@pytest.mark.parametrize(
    ("prompt", "worker_count"),
    [
        ("What is the capital of France?", 2),
        ("Compare the long-term tradeoffs of these two approaches.", 5),
        ("Brainstorm practical names for a small local application.", 5),
    ],
)
def test_common_task_types_reach_the_expected_worker_configuration(
    test_app, prompt, worker_count
):
    client, _, service = test_app

    response = start_job(
        client,
        prompt=prompt,
        agent_count=str(worker_count),
    )

    assert response.status_code == 202
    assert response.json()["agent_count"] == worker_count
    request = service.session_create_requests[-1]
    assert request["agent_count"] == worker_count
    assert request["files"] == []
    assert service.submissions[-1][1] == prompt


def test_one_small_text_file_is_uploaded_attached_and_persisted(test_app):
    client, store, service = test_app
    response = client.post(
        "/run",
        data=valid_form(),
        files=[("files", ("notes.txt", b"hello", "text/plain"))],
    )
    assert response.status_code == 202
    assert response.json()["attachment_count"] == 1
    saved = store.get(response.json()["job_id"])
    assert service.uploads == [
        {
            "filename": "notes.txt",
            "content_type": "text/plain",
            "size": 5,
            "body": b"hello",
            "safe_name": "001_notes.txt",
        }
    ]
    assert service.session_create_requests[0]["files"] == [
        RemoteFile("file-1", "/workspace/input/001_notes.txt")
    ]
    assert saved["temporary_openai_file_ids"] == ["file-1"]
    assert saved["workspace_paths"] == ["/workspace/input/001_notes.txt"]
    assert "/workspace/input/001_notes.txt" in service.submissions[-1][1]


def test_one_pdf_is_uploaded_without_extension_restriction(test_app):
    client, store, service = test_app
    pdf = b"%PDF-1.7\nmock pdf contents\n%%EOF"
    response = client.post(
        "/run",
        data=valid_form(agent_count="3"),
        files=[("files", ("paper.PDF", pdf, "application/pdf"))],
    )
    assert response.status_code == 202
    assert response.json()["agent_count"] == 3
    assert service.uploads[0] == {
        "filename": "paper.PDF",
        "content_type": "application/pdf",
        "size": len(pdf),
        "body": pdf,
        "safe_name": "001_paper.PDF",
    }
    saved = store.get(response.json()["job_id"])
    assert saved["temporary_openai_file_ids"] == ["file-1"]
    assert saved["workspace_paths"] == ["/workspace/input/001_paper.PDF"]
    assert service.session_create_requests[0]["files"] == [
        RemoteFile("file-1", "/workspace/input/001_paper.PDF")
    ]
    assert service.session_create_requests[0]["agent_count"] == 3


def test_mixed_files_support_both_multipart_names_and_safe_duplicate_paths(test_app):
    client, store, service = test_app
    response = client.post(
        "/run",
        data=valid_form(),
        files=[
            ("files", ("../same name?.txt", b"first", "text/plain")),
            ("files[]", (r"..\same name?.txt", b"second", "text/plain")),
            ("files", ("paper.pdf", b"%PDF-mock", "application/pdf")),
            ("files[]", ("data.bin", b"\x00\x01", "application/octet-stream")),
        ],
    )
    assert response.status_code == 202
    assert response.json()["attachment_count"] == 4
    expected_paths = [
        "/workspace/input/001_same_name_.txt",
        "/workspace/input/002_paper.pdf",
        "/workspace/input/003_same_name_.txt",
        "/workspace/input/004_data.bin",
    ]
    assert [item["safe_name"] for item in service.uploads] == [
        path.rsplit("/", 1)[-1] for path in expected_paths
    ]
    assert [item["body"] for item in service.uploads] == [
        b"first",
        b"%PDF-mock",
        b"second",
        b"\x00\x01",
    ]
    attached = service.session_create_requests[0]["files"]
    assert [item.workspace_path for item in attached] == expected_paths
    saved = store.get(response.json()["job_id"])
    assert saved["temporary_openai_file_ids"] == [
        "file-1",
        "file-2",
        "file-3",
        "file-4",
    ]
    assert saved["workspace_paths"] == expected_paths
    assert all(path in service.submissions[0][1] for path in expected_paths)


def test_file_count_and_size_limits_are_enforced(test_app, monkeypatch):
    client, _, service = test_app
    too_many = client.post(
        "/run",
        data=valid_form(),
        files=[
            ("files", (f"{index}.txt", b"x", "text/plain"))
            for index in range(MAX_FILES + 1)
        ],
    )
    assert too_many.status_code == 400
    assert service.session_creations == 0

    monkeypatch.setattr(app_module, "MAX_FILE_SIZE", 4)
    too_large = client.post(
        "/run",
        data=valid_form(job_id=str(uuid4())),
        files=[("files", ("large.bin", b"12345", "application/octet-stream"))],
    )
    assert too_large.status_code == 400
    assert service.session_creations == 0


@pytest.mark.parametrize(
    ("size", "is_allowed"),
    [(MAX_FILE_SIZE, True), (MAX_FILE_SIZE + 1, False)],
)
def test_exact_50_mib_per_file_boundary_without_allocating_payload(size, is_allowed):
    upload = UploadFile(
        BytesIO(),
        size=size,
        filename="boundary.bin",
        headers=Headers({"content-type": "application/octet-stream"}),
    )

    prepared = asyncio.run(app_module.prepare_uploads([upload]))

    if is_allowed:
        assert prepared[0].size == MAX_FILE_SIZE
        assert prepared[0].filename == "boundary.bin"
    else:
        assert prepared.status_code == 400
        assert b"50 MiB" in prepared.body


def test_client_job_id_makes_duplicate_post_idempotent(test_app):
    client, _, service = test_app
    job_id = str(uuid4())
    first = start_job(client, job_id=job_id)
    second = start_job(client, job_id=job_id)
    assert first.status_code == second.status_code == 202
    assert first.json()["job_id"] == second.json()["job_id"] == job_id
    assert service.session_creations == 1
    assert len(service.submissions) == 1


def test_luna_accepts_none_effort(test_app):
    client, _, _ = test_app
    response = start_job(client, model="gpt-6-luna", effort="none")
    assert response.status_code == 202
    assert response.json()["model"] == "gpt-6-luna"
    assert response.json()["effort"] == "none"


def test_job_reports_running_then_completed_and_saves_before_cleanup(test_app):
    client, store, service = test_app
    created = client.post(
        "/run",
        data=valid_form(),
        files=[("files", ("input.txt", b"source", "text/plain"))],
    ).json()
    job_id = created["job_id"]

    running = client.get(f"/jobs/{job_id}")
    assert running.status_code == 200
    assert running.json()["status"] == "running"

    service.snapshot = RemoteSnapshot(
        status="completed",
        result="# Final answer\n\nDone.",
        has_turn=True,
        remote_session_status="idle",
        remote_turn_status="completed",
    )
    completed = client.get(f"/jobs/{job_id}")
    assert completed.json()["status"] == "completed"
    assert completed.json()["result"].startswith("# Final answer")
    saved = store.get(job_id)
    assert saved["result"] == completed.json()["result"]
    assert saved["temporary_openai_file_ids"] == []
    assert saved["cleanup_completed_at"]
    assert service.deleted_files == ["file-1"]


def test_operational_logs_cover_lifecycle_without_payload_contents(test_app, caplog):
    client, _, service = test_app
    secret_prompt = "PROMPT-CONTENTS-MUST-NOT-BE-LOGGED"
    secret_file_contents = b"FILE-CONTENTS-MUST-NOT-BE-LOGGED"
    caplog.set_level(logging.INFO)

    created = client.post(
        "/run",
        data=valid_form(prompt=secret_prompt),
        files=[("files", ("notes.txt", secret_file_contents, "text/plain"))],
    ).json()
    service.snapshot = RemoteSnapshot(
        status="completed",
        result="Safe final result.",
        has_turn=True,
        remote_session_status="idle",
        remote_turn_status="completed",
    )
    client.get(f"/jobs/{created['job_id']}")

    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert f"job_id={created['job_id']}" in messages
    assert "session_id=sess-1" in messages
    assert "model=gpt-6.1-sol" in messages
    assert "effort=medium" in messages
    assert "workers=5" in messages
    assert "attachments=1" in messages
    assert "Local job state transition" in messages
    assert "OpenAI remote state transition" in messages
    assert "SMAC run completed" in messages
    assert "OpenAI file cleanup attempt" in messages
    assert "OpenAI file cleanup completed" in messages
    assert secret_prompt not in messages
    assert secret_file_contents.decode() not in messages


def test_local_persistence_failure_is_logged_without_record_contents(
    test_app, monkeypatch, caplog
):
    client, store, _ = test_app
    job_id = start_job(client).json()["job_id"]
    secret_record_value = "PERSISTED-SECRET-MUST-NOT-BE-LOGGED"

    def fail_replace(_source, _destination):
        raise OSError("simulated write failure")

    monkeypatch.setattr(jobs_module.os, "replace", fail_replace)
    caplog.set_level(logging.ERROR, logger="smac.jobs")

    with pytest.raises(OSError, match="simulated write failure"):
        store.update(job_id, {"last_error": secret_record_value})

    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "Local job persistence write failed" in messages
    assert f"job_id={job_id}" in messages
    assert "operation=update" in messages
    assert "error_type=OSError" in messages
    assert secret_record_value not in messages


def test_remote_failure_saves_error_before_cleaning_up_files(test_app):
    client, store, service = test_app
    created = client.post(
        "/run",
        data=valid_form(),
        files=[("files", ("input.txt", b"source", "text/plain"))],
    ).json()
    service.snapshot = RemoteSnapshot(
        status="failed",
        error="The remote agent failed.",
        has_turn=True,
        remote_session_status="failed",
        remote_turn_status="failed",
    )

    response = client.get(f"/jobs/{created['job_id']}")

    assert response.json()["status"] == "failed"
    assert response.json()["error"] == "The remote agent failed."
    saved = store.get(created["job_id"])
    assert saved["last_error"] == "The remote agent failed."
    assert saved["temporary_openai_file_ids"] == []
    assert saved["cleanup_completed_at"]
    assert service.deleted_files == ["file-1"]


def test_remote_cancellation_is_terminal_and_cleans_up_files(test_app):
    client, store, service = test_app
    created = client.post(
        "/run",
        data=valid_form(),
        files=[("files", ("input.txt", b"source", "text/plain"))],
    ).json()
    service.snapshot = RemoteSnapshot(
        status="cancelled",
        error="The OpenAI agent turn was cancelled.",
        has_turn=True,
        remote_session_status="idle",
        remote_turn_status="cancelled",
    )

    response = client.get(f"/jobs/{created['job_id']}")

    assert response.json()["status"] == "cancelled"
    assert "cancelled" in response.json()["error"].lower()
    assert store.get(created["job_id"])["status"] == "cancelled"
    assert service.deleted_files == ["file-1"]


def test_requires_action_remains_recoverable_and_keeps_files(test_app):
    client, store, service = test_app
    created = client.post(
        "/run",
        data=valid_form(),
        files=[("files", ("input.txt", b"source", "text/plain"))],
    ).json()
    service.snapshot = RemoteSnapshot(
        status="requires_action",
        error="The OpenAI session requires an external action.",
        has_turn=True,
        remote_session_status="requires_action",
        remote_turn_status="waiting",
    )

    response = client.get(f"/jobs/{created['job_id']}")

    assert response.json()["status"] == "requires_action"
    assert "requires an external action" in response.json()["error"]
    assert store.get(created["job_id"])["temporary_openai_file_ids"] == ["file-1"]
    assert service.deleted_files == []


def test_cleanup_failure_does_not_replace_successful_result(test_app):
    client, store, service = test_app
    created = client.post(
        "/run",
        data=valid_form(),
        files=[("files", ("input.txt", b"source", "text/plain"))],
    ).json()
    service.snapshot = RemoteSnapshot(
        status="completed",
        result="Recovered result.",
        has_turn=True,
        remote_session_status="idle",
        remote_turn_status="completed",
    )
    service.delete_error = connection_error()

    response = client.get(f"/jobs/{created['job_id']}")

    assert response.json()["status"] == "completed"
    assert response.json()["result"] == "Recovered result."
    saved = store.get(created["job_id"])
    assert saved["result"] == "Recovered result."
    assert saved["cleanup_pending_file_ids"] == ["file-1"]
    assert service.deleted_files == []


def test_cleanup_failure_does_not_replace_remote_failure(test_app):
    client, store, service = test_app
    created = client.post(
        "/run",
        data=valid_form(),
        files=[("files", ("input.txt", b"source", "text/plain"))],
    ).json()
    service.snapshot = RemoteSnapshot(
        status="failed",
        error="The remote agent failed.",
        has_turn=True,
        remote_session_status="failed",
        remote_turn_status="failed",
    )
    service.delete_error = connection_error()

    response = client.get(f"/jobs/{created['job_id']}")

    assert response.json()["status"] == "failed"
    assert response.json()["error"] == "The remote agent failed."
    saved = store.get(created["job_id"])
    assert saved["last_error"] == "The remote agent failed."
    assert saved["cleanup_pending_file_ids"] == ["file-1"]
    assert service.deleted_files == []


def test_lost_submission_ack_retries_same_event_without_new_session(test_app):
    client, store, service = test_app
    service.submit_error = connection_error()
    response = start_job(client)
    assert response.status_code == 503
    job_id = response.json()["job_id"]
    saved = store.get(job_id)
    assert saved["status"] == "connection_error"
    assert saved["pending_input"]
    original_key = saved["idempotency_key"]

    service.submit_error = None
    service.snapshot = RemoteSnapshot(
        status="starting", remote_session_status="idle", has_turn=False
    )
    recovered = client.get(f"/jobs/{job_id}")
    assert recovered.json()["status"] == "running"
    assert service.session_creations == 1
    assert [call[2] for call in service.submissions] == [original_key, original_key]
    assert "pending_input" not in store.get(job_id)


def test_lost_submission_ack_with_remote_turn_does_not_resubmit(test_app):
    client, store, service = test_app
    service.submit_error = connection_error()
    response = start_job(client)
    job_id = response.json()["job_id"]
    assert response.status_code == 503
    assert len(service.submissions) == 1

    service.submit_error = None
    service.snapshot = RemoteSnapshot(
        status="running",
        has_turn=True,
        remote_session_status="in_progress",
        remote_turn_status="in_progress",
    )
    recovered = client.get(f"/jobs/{job_id}")

    assert recovered.json()["status"] == "running"
    assert service.inspected_session_ids == ["sess-1"]
    assert service.session_creations == 1
    assert len(service.submissions) == 1
    saved = store.get(job_id)
    assert saved["session_id"] == "sess-1"
    assert saved["submission_state"] == "accepted"
    assert "pending_input" not in saved


@pytest.mark.parametrize("status_code", [408, 409])
def test_ambiguous_openai_status_keeps_job_recoverable(test_app, status_code):
    client, store, service = test_app
    service.submit_error = status_error(status_code)
    response = start_job(client)
    assert response.status_code == 503
    saved = store.get(response.json()["job_id"])
    assert saved["status"] == "connection_error"
    assert saved["submission_state"] == "pending"
    assert saved["pending_input"]
    assert classify_openai_error(service.submit_error) == "temporary"


def test_definitive_submission_failure_discards_pending_prompt(test_app):
    client, store, service = test_app
    service.submit_error = status_error(400)
    response = start_job(client)
    assert response.status_code == 502
    saved = store.get(response.json()["job_id"])
    assert saved["status"] == "failed"
    assert "pending_input" not in saved


def test_temporary_poll_failure_is_recoverable(test_app):
    client, store, service = test_app
    job_id = start_job(client).json()["job_id"]
    service.inspect_error = connection_error()
    offline = client.get(f"/jobs/{job_id}")
    assert offline.status_code == 200
    assert offline.json()["status"] == "connection_error"
    assert store.get(job_id)["status"] != "failed"
    assert store.get(job_id)["session_id"] == "sess-1"
    assert len(service.submissions) == 1


def test_temporary_poll_failure_keeps_uploaded_files_available(test_app, caplog):
    client, store, service = test_app
    caplog.set_level(logging.INFO)
    created = client.post(
        "/run",
        data=valid_form(),
        files=[("files", ("source.pdf", b"%PDF-mock", "application/pdf"))],
    ).json()
    job_id = created["job_id"]
    service.inspect_error = connection_error()

    offline = client.get(f"/jobs/{job_id}")

    assert offline.json()["status"] == "connection_error"
    saved = store.get(job_id)
    assert saved["session_id"] == "sess-1"
    assert saved["temporary_openai_file_ids"] == ["file-1"]
    assert saved["workspace_paths"] == ["/workspace/input/001_source.pdf"]
    assert service.deleted_files == []
    assert service.session_creations == 1
    assert len(service.uploads) == 1
    assert len(service.submissions) == 1

    service.inspect_error = None
    service.snapshot = RemoteSnapshot(
        status="completed",
        result="Recovered after reconnecting.",
        has_turn=True,
        remote_session_status="idle",
        remote_turn_status="completed",
    )
    restored = client.get(f"/jobs/{job_id}")
    assert restored.json()["status"] == "completed"
    assert restored.json()["result"] == "Recovered after reconnecting."
    assert store.get(job_id)["result"] == "Recovered after reconnecting."
    assert service.session_creations == 1
    assert service.inspected_session_ids == ["sess-1", "sess-1"]
    assert len(service.submissions) == 1
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "OpenAI connection unavailable" in messages
    assert "OpenAI connection restored" in messages


@pytest.mark.parametrize(
    "remote_message",
    ["Session not found", "Session expired", "Session was deleted"],
)
def test_missing_expired_or_deleted_openai_session_is_terminal(
    test_app, remote_message
):
    client, store, service = test_app
    job_id = start_job(client).json()["job_id"]
    service.inspect_error = not_found_error(remote_message)

    response = client.get(f"/jobs/{job_id}")

    assert response.json()["status"] == "failed"
    assert response.json()["error"] == (
        "The saved OpenAI session no longer exists or has expired."
    )
    assert store.get(job_id)["status"] == "failed"


def test_new_store_instance_recovers_persisted_session(test_app):
    client, store, service = test_app
    job_id = start_job(client).json()["job_id"]
    app.state.job_store = JobStore(store.root)
    service.store = app.state.job_store
    service.snapshot = RemoteSnapshot(
        status="completed",
        result="Recovered after restart.",
        has_turn=True,
        remote_session_status="idle",
        remote_turn_status="completed",
    )
    recovered = client.get(f"/jobs/{job_id}")
    assert recovered.json()["status"] == "completed"
    assert recovered.json()["result"] == "Recovered after restart."
    assert service.inspected_session_ids == ["sess-1"]
    assert service.find_calls == 0
    assert service.session_creations == 1
    assert len(service.submissions) == 1


def test_new_store_instance_keeps_files_for_running_persisted_session(test_app):
    client, store, service = test_app
    created = client.post(
        "/run",
        data=valid_form(),
        files=[("files", ("notes.txt", b"durable", "text/plain"))],
    ).json()
    job_id = created["job_id"]
    persisted_before_restart = store.get(job_id)

    app.state.job_store = JobStore(store.root)
    service.store = app.state.job_store
    service.snapshot = RemoteSnapshot(
        status="running",
        has_turn=True,
        remote_session_status="in_progress",
        remote_turn_status="in_progress",
    )
    recovered = client.get(f"/jobs/{job_id}")

    assert recovered.json()["status"] == "running"
    saved = app.state.job_store.get(job_id)
    assert saved["session_id"] == persisted_before_restart["session_id"] == "sess-1"
    assert saved["temporary_openai_file_ids"] == ["file-1"]
    assert saved["workspace_paths"] == ["/workspace/input/001_notes.txt"]
    assert service.inspected_session_ids == ["sess-1"]
    assert service.deleted_files == []
    assert service.session_creations == 1
    assert len(service.uploads) == 1
    assert len(service.submissions) == 1


@pytest.mark.parametrize("terminal_status", ["completed", "failed", "cancelled"])
def test_terminal_job_store_state_cannot_regress_to_running(
    test_app, terminal_status
):
    _, store, _ = test_app
    job_id = str(uuid4())
    now = datetime.now(UTC).isoformat()
    result = "Durable final result." if terminal_status == "completed" else None
    error = None if terminal_status == "completed" else "Durable terminal error."
    store.create_if_absent(
        {
            "job_id": job_id,
            "session_id": "sess-terminal",
            "created_at": now,
            "updated_at": now,
            "status": terminal_status,
            "model": "gpt-6.1-sol",
            "effort": "medium",
            "agent_count": 5,
            "attachment_count": 0,
            "result": result,
            "last_error": error,
        }
    )

    saved = store.update(
        job_id,
        {
            "status": "running",
            "result": "Late stale result.",
            "last_error": "Late stale error.",
        },
    )

    assert saved["status"] == terminal_status
    assert saved["result"] == result
    assert saved["last_error"] == error


def test_uncertain_session_miss_remains_recoverable(test_app, monkeypatch):
    client, store, service = test_app
    monkeypatch.setattr(app_module, "SESSION_CREATION_RECOVERY_MAX_MISSES", 3)
    job_id = start_uncertain_job(client, service)

    response = client.get(f"/jobs/{job_id}")

    assert response.json()["status"] == "connection_error"
    assert store.get(job_id)["session_recovery_misses"] == 1
    assert store.get(job_id)["session_creation_uncertain"] is True
    assert service.session_creations == 1


def test_metadata_based_session_creation_recovery_reuses_original_run(
    test_app, monkeypatch
):
    client, store, service = test_app
    monkeypatch.setattr(app_module, "SESSION_CREATION_RECOVERY_MAX_MISSES", 3)
    job_id = start_uncertain_job(client, service)
    assert client.get(f"/jobs/{job_id}").json()["status"] == "connection_error"

    service.recovered_session_id = "sess-recovered"
    service.snapshot = RemoteSnapshot(
        status="starting", remote_session_status="idle", has_turn=False
    )
    recovered = client.get(f"/jobs/{job_id}")

    assert recovered.json()["status"] == "running"
    saved = store.get(job_id)
    assert saved["session_id"] == "sess-recovered"
    assert "session_creation_uncertain" not in saved
    assert "session_recovery_misses" not in saved
    assert service.session_creations == 1
    assert len(service.submissions) == 1
    assert service.submissions[0][2] == f"smac-{job_id}-initial"


def test_uncertain_session_recovery_limit_causes_terminal_failure(
    test_app, monkeypatch
):
    client, store, service = test_app
    monkeypatch.setattr(app_module, "SESSION_CREATION_RECOVERY_MAX_MISSES", 2)
    job_id = start_uncertain_job(client, service)

    first = client.get(f"/jobs/{job_id}")
    abandoned = client.get(f"/jobs/{job_id}")

    assert first.json()["status"] == "connection_error"
    assert abandoned.json()["status"] == "failed"
    assert "could not be confirmed or recovered" in abandoned.json()["error"]
    saved = store.get(job_id)
    assert saved["submission_state"] == "abandoned"
    assert "pending_input" not in saved
    assert "session_creation_uncertain" not in saved
    assert service.session_creations == 1
    assert service.submissions == []


def test_uncertain_session_recovery_survives_application_restart(
    test_app, monkeypatch
):
    client, store, service = test_app
    monkeypatch.setattr(app_module, "SESSION_CREATION_RECOVERY_MAX_MISSES", 3)
    job_id = start_uncertain_job(client, service)
    assert client.get(f"/jobs/{job_id}").json()["status"] == "connection_error"
    assert store.get(job_id)["session_recovery_misses"] == 1

    app.state.job_store = JobStore(store.root)
    service.store = app.state.job_store
    service.recovered_session_id = "sess-after-restart"
    service.snapshot = RemoteSnapshot(
        status="running",
        has_turn=True,
        remote_session_status="in_progress",
        remote_turn_status="in_progress",
    )
    recovered = client.get(f"/jobs/{job_id}")

    assert recovered.json()["status"] == "running"
    saved = app.state.job_store.get(job_id)
    assert saved["session_id"] == "sess-after-restart"
    assert "session_recovery_misses" not in saved
    assert service.session_creations == 1


def test_uncertain_session_network_errors_do_not_consume_recovery_limit(
    test_app, monkeypatch
):
    client, store, service = test_app
    monkeypatch.setattr(app_module, "SESSION_CREATION_RECOVERY_MAX_MISSES", 2)
    job_id = start_uncertain_job(client, service)
    assert client.get(f"/jobs/{job_id}").json()["status"] == "connection_error"
    assert store.get(job_id)["session_recovery_misses"] == 1

    service.find_error = connection_error()
    for _ in range(3):
        response = client.get(f"/jobs/{job_id}")
        assert response.json()["status"] == "connection_error"
        assert store.get(job_id)["session_recovery_misses"] == 1

    service.find_error = None
    abandoned = client.get(f"/jobs/{job_id}")
    assert abandoned.json()["status"] == "failed"
    assert service.session_creations == 1


def test_interrupted_pre_session_job_eventually_becomes_terminal(test_app):
    client, store, _ = test_app
    job_id = str(uuid4())
    old = (
        datetime.now(UTC) - timedelta(seconds=STARTUP_STALE_SECONDS + 1)
    ).isoformat()
    record = {
        "job_id": job_id,
        "session_id": None,
        "created_at": old,
        "updated_at": old,
        "status": "starting",
        "model": "gpt-6.1-sol",
        "effort": "medium",
        "agent_count": 5,
        "attachment_count": 0,
        "result": None,
        "last_error": None,
        "temporary_openai_file_ids": [],
        "workspace_paths": [],
        "idempotency_key": f"smac-{job_id}-initial",
        "submission_state": "pending",
        "startup_phase": "creating_session",
        "startup_progress_at": old,
        "pending_input": "Do the task.",
    }
    store.create_if_absent(record)

    recovered = client.get(f"/jobs/{job_id}")
    assert recovered.json()["status"] == "failed"
    assert "pending_input" not in store.get(job_id)


def test_definitive_recovery_error_is_not_reported_as_connectivity(test_app):
    client, store, service = test_app
    job_id = start_job(client).json()["job_id"]
    service.inspect_error = status_error(400)
    response = client.get(f"/jobs/{job_id}")
    assert response.json()["status"] == "failed"
    assert store.get(job_id)["status"] == "failed"


def test_recent_jobs_and_missing_job(test_app):
    client, _, _ = test_app
    created = start_job(client).json()
    recent = client.get("/jobs")
    assert recent.status_code == 200
    assert recent.json()[0]["job_id"] == created["job_id"]
    assert "result" not in recent.json()[0]
    assert client.get(f"/jobs/{uuid4()}").status_code == 404


def test_smac_skill_is_implemented_with_required_front_matter():
    skill = (Path(__file__).parents[1] / "skills/smac/SKILL.md").read_text()

    assert skill.startswith("---\n")
    assert "\nname: smac\n" in skill
    assert "\ndescription:" in skill
    assert "\n# SMAC\n" in skill
    assert "# TODO" not in skill


def test_api_key_is_not_in_frontend_source():
    static_root = Path(__file__).parents[1] / "static"
    browser_source = "\n".join(path.read_text() for path in static_root.iterdir())
    assert "OPENAI_API_KEY" not in browser_source


def test_uploaded_filename_is_sanitized_and_collision_prefixed():
    assert sanitize_filename("../../my notes?.txt", 7) == "007_my_notes_.txt"


def test_session_recovery_search_paginates():
    class Page:
        def __init__(self, data, next_page=None):
            self.data = data
            self.next_page = next_page

        def has_next_page(self):
            return self.next_page is not None

        def get_next_page(self):
            return self.next_page

    target = str(uuid4())
    second = Page([{"id": "sess-found", "metadata": {"smac_job_id": target}}])
    first = Page([{"id": "sess-other", "metadata": {}}], second)

    service = OpenAIService.__new__(OpenAIService)
    service.client = type(
        "Client",
        (),
        {
            "beta": type(
                "Beta",
                (),
                {
                    "agents": type(
                        "Agents",
                        (),
                        {
                            "sessions": type(
                                "Sessions",
                                (),
                                {"list": staticmethod(lambda **_kwargs: first)},
                            )()
                        },
                    )()
                },
            )()
        },
    )()
    assert service.find_session(target) == "sess-found"


def test_session_inspection_uses_root_turn_instead_of_newer_worker_turn():
    class Page:
        def __init__(self, data, next_page=None):
            self.data = data
            self.next_page = next_page

        def has_next_page(self):
            return self.next_page is not None

        def get_next_page(self):
            return self.next_page

    root_page = Page(
        [
            {
                "id": "turn-root",
                "subagent_id": None,
                "status": "completed",
            }
        ]
    )
    turns_page = Page(
        [
            {
                "id": "turn-worker",
                "subagent_id": "agent-worker",
                "status": "completed",
            }
        ],
        root_page,
    )
    requested_turns: list[str] = []

    def list_items(turn_id, **_kwargs):
        requested_turns.append(turn_id)
        return Page(
            [
                {
                    "type": "message",
                    "role": "assistant",
                    "phase": "final_answer",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Master result"}],
                }
            ]
        )

    turns = SimpleNamespace(
        list=lambda *_args, **_kwargs: turns_page,
        items=SimpleNamespace(list=list_items),
    )
    sessions = SimpleNamespace(
        retrieve=lambda _session_id: {"status": "idle"},
        turns=turns,
    )
    service = OpenAIService.__new__(OpenAIService)
    service.client = SimpleNamespace(
        beta=SimpleNamespace(agents=SimpleNamespace(sessions=sessions))
    )

    snapshot = service.inspect_session("sess-1")
    assert snapshot.status == "completed"
    assert snapshot.result == "Master result"
    assert requested_turns == ["turn-root"]


def test_completed_session_with_empty_master_output_is_failed():
    turns = SimpleNamespace(
        list=lambda *_args, **_kwargs: SimpleNamespace(
            data=[
                {
                    "id": "turn-root",
                    "subagent_id": None,
                    "status": "completed",
                }
            ]
        ),
        items=SimpleNamespace(
            list=lambda *_args, **_kwargs: SimpleNamespace(data=[])
        ),
    )
    sessions = SimpleNamespace(
        retrieve=lambda _session_id: {"status": "idle"},
        turns=turns,
    )
    service = OpenAIService.__new__(OpenAIService)
    service.client = SimpleNamespace(
        beta=SimpleNamespace(agents=SimpleNamespace(sessions=sessions))
    )

    snapshot = service.inspect_session("sess-1")

    assert snapshot.status == "failed"
    assert snapshot.error == "The agent completed without a final output."


@pytest.mark.parametrize(
    "session, expected_error",
    [
        ({}, "incomplete session metadata"),
        ({"status": "unexpected"}, "unexpected session status"),
    ],
)
def test_malformed_or_unexpected_remote_session_metadata_is_failed(
    session, expected_error
):
    sessions = SimpleNamespace(
        retrieve=lambda _session_id: session,
        turns=SimpleNamespace(
            list=lambda *_args, **_kwargs: pytest.fail(
                "turns should not be read for invalid session metadata"
            )
        ),
    )
    service = OpenAIService.__new__(OpenAIService)
    service.client = SimpleNamespace(
        beta=SimpleNamespace(agents=SimpleNamespace(sessions=sessions))
    )

    snapshot = service.inspect_session("sess-1")

    assert snapshot.status == "failed"
    assert expected_error in snapshot.error.lower()


def test_incomplete_root_turn_metadata_is_failed():
    turns = SimpleNamespace(
        list=lambda *_args, **_kwargs: SimpleNamespace(
            data=[{"subagent_id": None, "status": "completed"}]
        )
    )
    sessions = SimpleNamespace(
        retrieve=lambda _session_id: {"status": "idle"},
        turns=turns,
    )
    service = OpenAIService.__new__(OpenAIService)
    service.client = SimpleNamespace(
        beta=SimpleNamespace(agents=SimpleNamespace(sessions=sessions))
    )

    snapshot = service.inspect_session("sess-1")

    assert snapshot.status == "failed"
    assert "incomplete root turn metadata" in snapshot.error.lower()


def test_files_api_deletion_failure_is_exposed_to_cleanup_caller():
    deletion_error = connection_error()

    def fail_delete(_file_id):
        raise deletion_error

    service = OpenAIService.__new__(OpenAIService)
    service.client = SimpleNamespace(files=SimpleNamespace(delete=fail_delete))

    with pytest.raises(APIConnectionError) as caught:
        service.delete_file("file-1")

    assert caught.value is deletion_error


def test_already_deleted_openai_file_is_a_successful_cleanup():
    def missing_delete(_file_id):
        raise not_found_error("File was already deleted")

    service = OpenAIService.__new__(OpenAIService)
    service.client = SimpleNamespace(files=SimpleNamespace(delete=missing_delete))

    assert service.delete_file("file-1") is None
