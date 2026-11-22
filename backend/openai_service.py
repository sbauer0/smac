from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Literal
from zipfile import ZIP_DEFLATED, ZipFile

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)

from .config import OPENAI_FILE_EXPIRY_SECONDS


SMAC_SKILL_DIR = Path(__file__).resolve().parent.parent / "skills" / "smac"
SMAC_MASTER_INSTRUCTIONS = """Use the `smac` skill for this task.

The requested worker count is {agent_count}, excluding the master. Follow the skill and return only the master's final answer."""


@dataclass(frozen=True)
class PreparedUpload:
    filename: str
    content_type: str | None
    file: BinaryIO
    size: int


@dataclass(frozen=True)
class RemoteFile:
    file_id: str
    workspace_path: str


@dataclass(frozen=True)
class RemoteSnapshot:
    status: Literal[
        "starting", "running", "completed", "failed", "cancelled", "requires_action"
    ]
    result: str | None = None
    error: str | None = None
    has_turn: bool = False
    remote_session_status: str | None = None
    remote_turn_status: str | None = None


def sanitize_filename(filename: str, index: int) -> str:
    leaf = filename.replace("\\", "/").rsplit("/", 1)[-1]
    leaf = re.sub(r"[^A-Za-z0-9._-]+", "_", leaf).strip("._")
    if not leaf:
        leaf = "file"
    leaf = leaf[:180]
    return f"{index:03d}_{leaf}"


def build_task_input(prompt: str, files: list[RemoteFile]) -> str:
    if not files:
        return prompt
    paths = "\n".join(f"- {item.workspace_path}" for item in files)
    return f"{prompt}\n\nAttached source files are available at:\n{paths}"


def build_inline_smac_skill() -> dict[str, Any]:
    manifest_path = SMAC_SKILL_DIR / "SKILL.md"
    manifest = manifest_path.read_text(encoding="utf-8")
    if not manifest.startswith("---\n") or "\n---\n" not in manifest[4:]:
        raise RuntimeError("SMAC skill has invalid front matter.")
    front_matter = manifest[4:].split("\n---\n", 1)[0]
    metadata: dict[str, str] = {}
    for line in front_matter.splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip() in {"name", "description"}:
            metadata[key.strip()] = value.strip().strip("\"'")
    if not metadata.get("name") or not metadata.get("description"):
        raise RuntimeError("SMAC skill front matter requires name and description.")

    archive_buffer = BytesIO()
    with ZipFile(archive_buffer, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(SMAC_SKILL_DIR.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(SMAC_SKILL_DIR.parent))

    return {
        "type": "inline",
        "name": metadata["name"],
        "description": metadata["description"],
        "source": {
            "type": "base64",
            "media_type": "application/zip",
            "data": base64.b64encode(archive_buffer.getvalue()).decode("ascii"),
        },
    }


def _value(source: Any, name: str, default: Any = None) -> Any:
    if isinstance(source, dict):
        return source.get(name, default)
    return getattr(source, name, default)


def _safe_remote_error(error: Any, fallback: str) -> str:
    if not error:
        return fallback
    if isinstance(error, str):
        return error
    message = _value(error, "message")
    return str(message) if message else fallback


def _page_items(page: Any):
    while True:
        yield from _value(page, "data", [])
        has_next = getattr(page, "has_next_page", None)
        if not callable(has_next) or not has_next():
            return
        page = page.get_next_page()


class OpenAIService:
    def __init__(self, api_key: str):
        # Explicit application-level recovery is safer than an opaque retry for
        # session creation, which has no documented idempotency parameter.
        self.client = OpenAI(api_key=api_key, timeout=60.0, max_retries=0)

    def upload_file(self, upload: PreparedUpload, index: int) -> RemoteFile:
        safe_name = sanitize_filename(upload.filename, index)
        upload.file.seek(0)
        uploaded = self.client.files.create(
            file=(safe_name, upload.file, upload.content_type or "application/octet-stream"),
            purpose="user_data",
            expires_after={
                "anchor": "created_at",
                "seconds": OPENAI_FILE_EXPIRY_SECONDS,
            },
        )
        return RemoteFile(
            file_id=uploaded.id,
            workspace_path=f"/workspace/input/{safe_name}",
        )

    def create_session(
        self,
        *,
        job_id: str,
        model: str,
        effort: str,
        agent_count: int,
        files: list[RemoteFile],
    ) -> str:
        environment: dict[str, Any] = {
            "type": "openai_hosted",
            "skills": [build_inline_smac_skill()],
        }
        if files:
            environment["files"] = [
                {
                    "type": "file_id",
                    "file_id": item.file_id,
                    "path": item.workspace_path,
                }
                for item in files
            ]

        session = self.client.beta.agents.sessions.create(
            agent={
                "model": model,
                "reasoning": {"effort": effort},
                "multi_agent": {
                    "enabled": True,
                    "max_concurrent_subagents": agent_count,
                },
                "instructions": SMAC_MASTER_INSTRUCTIONS.format(
                    agent_count=agent_count
                ),
            },
            environment=environment,
            metadata={"smac_job_id": job_id},
        )
        return session.id

    def find_session(self, job_id: str) -> str | None:
        page = self.client.beta.agents.sessions.list(order="desc", limit=100)
        for session in _page_items(page):
            metadata = _value(session, "metadata", {}) or {}
            if _value(metadata, "smac_job_id") == job_id:
                return str(_value(session, "id"))
        return None

    def submit_initial_input(
        self, *, session_id: str, task_input: str, idempotency_key: str
    ) -> None:
        self.client.beta.agents.sessions.events.create(
            session_id,
            idempotency_key=idempotency_key,
            events=[
                {
                    "type": "agent.session.input.message",
                    "input": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": task_input}
                            ],
                        }
                    ],
                }
            ],
        )

    def inspect_session(self, session_id: str) -> RemoteSnapshot:
        session = self.client.beta.agents.sessions.retrieve(session_id)
        session_status = _value(session, "status")
        if not isinstance(session_status, str) or not session_status:
            return RemoteSnapshot(
                status="failed",
                error="OpenAI returned incomplete session metadata.",
            )
        if session_status not in {
            "idle",
            "in_progress",
            "requires_action",
            "failed",
        }:
            return RemoteSnapshot(
                status="failed",
                error="OpenAI returned an unexpected session status.",
                remote_session_status=session_status,
            )

        if session_status == "requires_action":
            return RemoteSnapshot(
                status="requires_action",
                error="The OpenAI session requires an external action.",
                remote_session_status=session_status,
            )
        if session_status == "failed":
            return RemoteSnapshot(
                status="failed",
                error=_safe_remote_error(
                    _value(session, "error"), "The OpenAI session failed."
                ),
                remote_session_status=session_status,
            )

        turns_page = self.client.beta.agents.sessions.turns.list(
            session_id, order="desc", limit=100
        )
        turn = next(
            (
                candidate
                for candidate in _page_items(turns_page)
                if _value(candidate, "subagent_id") is None
            ),
            None,
        )
        if turn is None:
            return RemoteSnapshot(
                status="running" if session_status == "in_progress" else "starting",
                remote_session_status=session_status,
            )

        turn_id = _value(turn, "id")
        turn_status = _value(turn, "status")
        if (
            not isinstance(turn_id, str)
            or not turn_id
            or not isinstance(turn_status, str)
            or not turn_status
        ):
            return RemoteSnapshot(
                status="failed",
                error="OpenAI returned incomplete root turn metadata.",
                has_turn=True,
                remote_session_status=session_status,
                remote_turn_status=(
                    turn_status if isinstance(turn_status, str) else None
                ),
            )
        common = {
            "has_turn": True,
            "remote_session_status": session_status,
            "remote_turn_status": turn_status,
        }
        if turn_status == "completed":
            result = self._final_output(session_id, turn_id)
            if not result:
                return RemoteSnapshot(
                    status="failed",
                    error="The agent completed without a final output.",
                    **common,
                )
            return RemoteSnapshot(status="completed", result=result, **common)
        if turn_status == "failed":
            return RemoteSnapshot(
                status="failed",
                error=_safe_remote_error(
                    _value(turn, "error"), "The OpenAI agent turn failed."
                ),
                **common,
            )
        if turn_status == "cancelled":
            return RemoteSnapshot(
                status="cancelled", error="The OpenAI agent turn was cancelled.", **common
            )
        if turn_status == "waiting":
            return RemoteSnapshot(
                status="requires_action",
                error="The OpenAI agent turn is waiting for an external action.",
                **common,
            )
        return RemoteSnapshot(status="running", **common)

    def _final_output(self, session_id: str, turn_id: str) -> str | None:
        page = self.client.beta.agents.sessions.turns.items.list(
            turn_id,
            session_id=session_id,
            order="asc",
            limit=100,
        )
        final_text: str | None = None
        for item in _page_items(page):
            if (
                _value(item, "type") == "message"
                and _value(item, "role") == "assistant"
                and _value(item, "phase") == "final_answer"
                and _value(item, "status") == "completed"
            ):
                text = self._message_text(item)
                if text:
                    final_text = text
        return final_text

    @staticmethod
    def _message_text(item: Any) -> str | None:
        parts = [
            str(_value(content, "text"))
            for content in _value(item, "content", [])
            if _value(content, "type") == "output_text" and _value(content, "text")
        ]
        text = "\n".join(parts).strip()
        return text or None

    def delete_file(self, file_id: str) -> None:
        try:
            self.client.files.delete(file_id)
        except NotFoundError:
            return


def classify_openai_error(error: Exception) -> Literal[
    "temporary", "authentication", "not_found", "request"
]:
    if isinstance(error, AuthenticationError):
        return "authentication"
    if isinstance(error, NotFoundError):
        return "not_found"
    if isinstance(
        error,
        (
            APIConnectionError,
            APITimeoutError,
            RateLimitError,
            InternalServerError,
        ),
    ):
        return "temporary"
    if isinstance(error, APIStatusError):
        status_code = getattr(error, "status_code", None)
        if status_code in {408, 409, 425, 429} or (
            isinstance(status_code, int) and status_code >= 500
        ):
            return "temporary"
    return "request"


def session_creation_outcome_uncertain(error: Exception) -> bool:
    """Return true only when session creation may have reached OpenAI."""
    if isinstance(error, (APIConnectionError, APITimeoutError, InternalServerError)):
        return True
    if isinstance(error, APIStatusError):
        status_code = getattr(error, "status_code", None)
        return status_code in {408, 409} or (
            isinstance(status_code, int) and status_code >= 500
        )
    return False


def safe_openai_error(error: Exception) -> str:
    category = classify_openai_error(error)
    if category == "authentication":
        return "OpenAI authentication failed. Check OPENAI_API_KEY."
    if category == "not_found":
        return "The saved OpenAI session no longer exists or has expired."
    if isinstance(error, RateLimitError):
        return "OpenAI is rate limiting requests. Try again shortly."
    if category == "temporary":
        return "Unable to contact OpenAI. The remote job may still be running."
    return "OpenAI rejected the request. Check the server logs for details."
