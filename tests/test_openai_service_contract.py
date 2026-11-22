from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call
from zipfile import ZipFile

from backend.config import OPENAI_FILE_EXPIRY_SECONDS
from backend.openai_service import (
    SMAC_MASTER_INSTRUCTIONS,
    OpenAIService,
    PreparedUpload,
    RemoteFile,
)


class Page:
    def __init__(self, data, next_page=None):
        self.data = data
        self.next_page = next_page

    def has_next_page(self):
        return self.next_page is not None

    def get_next_page(self):
        return self.next_page


def service_with_client(client) -> OpenAIService:
    service = OpenAIService.__new__(OpenAIService)
    service.client = client
    return service


def assert_inline_smac_skill(skill):
    assert skill["type"] == "inline"
    assert skill["name"] == "smac"
    assert skill["description"]
    assert skill["source"]["type"] == "base64"
    assert skill["source"]["media_type"] == "application/zip"
    with ZipFile(BytesIO(base64.b64decode(skill["source"]["data"]))) as archive:
        assert "smac/SKILL.md" in archive.namelist()
        bundled_manifest = archive.read("smac/SKILL.md").decode("utf-8")
    expected_manifest = (
        Path(__file__).parents[1] / "skills" / "smac" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert bundled_manifest == expected_manifest


def test_upload_file_uses_sanitized_hosted_workspace_path_and_file_contract():
    create_file = Mock(return_value=SimpleNamespace(id="file-notes"))
    service = service_with_client(
        SimpleNamespace(files=SimpleNamespace(create=create_file))
    )
    contents = BytesIO(b"contract test")
    contents.seek(4)
    upload = PreparedUpload(
        filename=r"../../unsafe\draft notes?.txt",
        content_type="text/plain",
        file=contents,
        size=len(contents.getvalue()),
    )

    remote_file = service.upload_file(upload, 7)

    assert remote_file == RemoteFile(
        file_id="file-notes",
        workspace_path="/workspace/input/007_draft_notes_.txt",
    )
    create_file.assert_called_once_with(
        file=("007_draft_notes_.txt", contents, "text/plain"),
        purpose="user_data",
        expires_after={
            "anchor": "created_at",
            "seconds": OPENAI_FILE_EXPIRY_SECONDS,
        },
    )
    assert contents.tell() == 0


def test_pdf_upload_preserves_mime_type_and_uses_files_api_contract():
    create_file = Mock(return_value=SimpleNamespace(id="file-paper"))
    service = service_with_client(
        SimpleNamespace(files=SimpleNamespace(create=create_file))
    )
    contents = BytesIO(b"%PDF-1.7\nmock\n%%EOF")
    upload = PreparedUpload(
        filename="paper.pdf",
        content_type="application/pdf",
        file=contents,
        size=len(contents.getvalue()),
    )

    remote_file = service.upload_file(upload, 1)

    assert remote_file == RemoteFile(
        file_id="file-paper",
        workspace_path="/workspace/input/001_paper.pdf",
    )
    create_file.assert_called_once_with(
        file=("001_paper.pdf", contents, "application/pdf"),
        purpose="user_data",
        expires_after={
            "anchor": "created_at",
            "seconds": OPENAI_FILE_EXPIRY_SECONDS,
        },
    )


def test_create_session_without_files_uses_empty_hosted_environment():
    create_session = Mock(return_value=SimpleNamespace(id="sess-no-files"))
    sessions = SimpleNamespace(create=create_session)
    service = service_with_client(
        SimpleNamespace(
            beta=SimpleNamespace(agents=SimpleNamespace(sessions=sessions))
        )
    )

    session_id = service.create_session(
        job_id="job-no-files",
        model="gpt-6-luna",
        effort="low",
        agent_count=2,
        files=[],
    )

    assert session_id == "sess-no-files"
    environment = create_session.call_args.kwargs["environment"]
    assert environment["type"] == "openai_hosted"
    assert "files" not in environment
    assert len(environment["skills"]) == 1
    assert_inline_smac_skill(environment["skills"][0])


def test_create_session_sends_agent_environment_files_and_recovery_metadata():
    create_session = Mock(return_value=SimpleNamespace(id="sess-contract"))
    sessions = SimpleNamespace(create=create_session)
    service = service_with_client(
        SimpleNamespace(
            beta=SimpleNamespace(agents=SimpleNamespace(sessions=sessions))
        )
    )
    files = [
        RemoteFile("file-paper", "/workspace/input/001_paper.pdf"),
        RemoteFile("file-notes", "/workspace/input/002_notes.txt"),
    ]

    session_id = service.create_session(
        job_id="job-contract",
        model="gpt-6-astra",
        effort="xhigh",
        agent_count=7,
        files=files,
    )

    assert session_id == "sess-contract"
    request = create_session.call_args.kwargs
    assert request["agent"] == {
        "model": "gpt-6-astra",
        "reasoning": {"effort": "xhigh"},
        "multi_agent": {
            "enabled": True,
            "max_concurrent_subagents": 7,
        },
        "instructions": SMAC_MASTER_INSTRUCTIONS.format(agent_count=7),
    }
    assert request["environment"]["type"] == "openai_hosted"
    assert request["environment"]["files"] == [
        {
            "type": "file_id",
            "file_id": "file-paper",
            "path": "/workspace/input/001_paper.pdf",
        },
        {
            "type": "file_id",
            "file_id": "file-notes",
            "path": "/workspace/input/002_notes.txt",
        },
    ]
    assert len(request["environment"]["skills"]) == 1
    assert_inline_smac_skill(request["environment"]["skills"][0])
    assert request["metadata"] == {"smac_job_id": "job-contract"}
    instructions = request["agent"]["instructions"]
    assert "Use the `smac` skill" in instructions
    assert "requested worker count is 7" in instructions


def test_initial_input_submission_forwards_the_same_persisted_idempotency_key():
    create_event = Mock()
    sessions = SimpleNamespace(events=SimpleNamespace(create=create_event))
    service = service_with_client(
        SimpleNamespace(
            beta=SimpleNamespace(agents=SimpleNamespace(sessions=sessions))
        )
    )
    persisted_key = "smac-job-contract-initial"
    expected_events = [
        {
            "type": "agent.session.input.message",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Compare these sources."}
                    ],
                }
            ],
        }
    ]

    service.submit_initial_input(
        session_id="sess-contract",
        task_input="Compare these sources.",
        idempotency_key=persisted_key,
    )
    service.submit_initial_input(
        session_id="sess-contract",
        task_input="Compare these sources.",
        idempotency_key=persisted_key,
    )

    assert create_event.call_args_list == [
        call(
            "sess-contract",
            idempotency_key=persisted_key,
            events=expected_events,
        ),
        call(
            "sess-contract",
            idempotency_key=persisted_key,
            events=expected_events,
        ),
    ]


def test_session_recovery_listing_contract_paginates_to_metadata_match():
    target_page = Page(
        [
            {
                "id": "sess-contract",
                "metadata": {"smac_job_id": "job-contract"},
            }
        ]
    )
    first_page = Page(
        [{"id": "sess-other", "metadata": {"smac_job_id": "job-other"}}],
        target_page,
    )
    list_sessions = Mock(return_value=first_page)
    sessions = SimpleNamespace(list=list_sessions)
    service = service_with_client(
        SimpleNamespace(
            beta=SimpleNamespace(agents=SimpleNamespace(sessions=sessions))
        )
    )

    assert service.find_session("job-contract") == "sess-contract"
    list_sessions.assert_called_once_with(order="desc", limit=100)


def test_inspection_retrieves_session_finds_root_turn_and_extracts_final_result():
    root_turn_page = Page(
        [
            {
                "id": "turn-root",
                "subagent_id": None,
                "status": "completed",
            }
        ]
    )
    worker_turn_page = Page(
        [
            {
                "id": "turn-worker",
                "subagent_id": "worker-1",
                "status": "completed",
            }
        ],
        root_turn_page,
    )
    last_items_page = Page(
        [
            {
                "type": "message",
                "role": "assistant",
                "phase": "final_answer",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": "Final section one."},
                    {"type": "tool_call", "text": "ignored"},
                    {"type": "output_text", "text": "Final section two."},
                ],
            }
        ]
    )
    first_items_page = Page(
        [
            {
                "type": "message",
                "role": "assistant",
                "phase": "analysis",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Hidden analysis"}],
            },
            {
                "type": "message",
                "role": "user",
                "phase": "final_answer",
                "status": "completed",
                "content": [{"type": "output_text", "text": "User text"}],
            },
            {
                "type": "message",
                "role": "assistant",
                "phase": "final_answer",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Earlier draft"}],
            },
        ],
        last_items_page,
    )
    retrieve_session = Mock(return_value={"id": "sess-contract", "status": "idle"})
    list_turns = Mock(return_value=worker_turn_page)
    list_items = Mock(return_value=first_items_page)
    turns = SimpleNamespace(
        list=list_turns,
        items=SimpleNamespace(list=list_items),
    )
    sessions = SimpleNamespace(retrieve=retrieve_session, turns=turns)
    service = service_with_client(
        SimpleNamespace(
            beta=SimpleNamespace(agents=SimpleNamespace(sessions=sessions))
        )
    )

    snapshot = service.inspect_session("sess-contract")

    retrieve_session.assert_called_once_with("sess-contract")
    list_turns.assert_called_once_with("sess-contract", order="desc", limit=100)
    list_items.assert_called_once_with(
        "turn-root",
        session_id="sess-contract",
        order="asc",
        limit=100,
    )
    assert snapshot.status == "completed"
    assert snapshot.result == "Final section one.\nFinal section two."
    assert snapshot.remote_session_status == "idle"
    assert snapshot.remote_turn_status == "completed"
