from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID


TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
logger = logging.getLogger("smac.jobs")


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def normalize_job_id(value: str) -> str:
    parsed = UUID(value)
    normalized = str(parsed)
    if normalized != value.lower():
        raise ValueError("Invalid job ID")
    return normalized


class JobStore:
    """Small atomic JSON job registry suitable for a single local app instance."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, job_id: str) -> Path:
        return self.root / f"{normalize_job_id(job_id)}.json"

    def get(self, job_id: str) -> dict[str, Any] | None:
        try:
            path = self._path(job_id)
        except (TypeError, ValueError):
            return None

        with self._lock:
            if not path.is_file():
                return None
            try:
                with path.open("r", encoding="utf-8") as handle:
                    return json.load(handle)
            except (OSError, json.JSONDecodeError) as error:
                logger.error(
                    "Local job persistence read failed job_id=%s error_type=%s",
                    job_id,
                    type(error).__name__,
                )
                return None

    def create_if_absent(self, record: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        job_id = normalize_job_id(record["job_id"])
        path = self._path(job_id)
        with self._lock:
            existing = self.get(job_id)
            if existing is not None:
                return existing, False
            try:
                self._write_new_atomic(path, record)
                return record, True
            except FileExistsError:
                existing = self.get(job_id)
                if existing is None:
                    raise
                return existing, False

    def update(
        self,
        job_id: str,
        changes: dict[str, Any] | None = None,
        *,
        remove: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        path = self._path(job_id)
        with self._lock:
            current = self.get(job_id)
            if current is None:
                raise KeyError(job_id)
            updates = dict(changes or {})
            current_status = current.get("status")
            incoming_status = updates.get("status")
            if (
                current_status in TERMINAL_STATUSES
                and incoming_status is not None
                and incoming_status != current_status
            ):
                # A late poll or POST acknowledgement must never regress an
                # already durable terminal result.
                for key in ("status", "last_error", "result", "completed_at"):
                    updates.pop(key, None)
            current.update(updates)
            for key in remove:
                current.pop(key, None)
            current["updated_at"] = utc_now()
            self._write_atomic(path, current)
            persisted_status = current.get("status")
            if current_status != persisted_status:
                logger.info(
                    "Local job state transition job_id=%s session_id=%s state=%s->%s",
                    job_id,
                    current.get("session_id"),
                    current_status,
                    persisted_status,
                )
            return current

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        with self._lock:
            for path in self.root.glob("*.json"):
                try:
                    with path.open("r", encoding="utf-8") as handle:
                        records.append(json.load(handle))
                except (OSError, json.JSONDecodeError) as error:
                    logger.error(
                        "Local job persistence read failed job_id=%s error_type=%s",
                        path.stem,
                        type(error).__name__,
                    )
                    continue
        records.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return records[:limit]

    def _write_atomic(self, destination: Path, data: dict[str, Any]) -> None:
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                dir=self.root,
                prefix=f".{destination.stem}.",
                suffix=".tmp",
            )
        except Exception as error:
            logger.error(
                "Local job persistence write failed job_id=%s operation=update error_type=%s",
                destination.stem,
                type(error).__name__,
            )
            raise
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, destination)
            self._fsync_directory()
        except Exception as error:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            logger.error(
                "Local job persistence write failed job_id=%s operation=update error_type=%s",
                destination.stem,
                type(error).__name__,
            )
            raise

    def _write_new_atomic(self, destination: Path, data: dict[str, Any]) -> None:
        """Publish a complete new record without replacing a concurrent creator."""
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                dir=self.root,
                prefix=f".{destination.stem}.",
                suffix=".tmp",
            )
        except Exception as error:
            logger.error(
                "Local job persistence write failed job_id=%s operation=create error_type=%s",
                destination.stem,
                type(error).__name__,
            )
            raise
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary_name, destination)
            os.unlink(temporary_name)
            self._fsync_directory()
        except Exception as error:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            if not isinstance(error, FileExistsError):
                logger.error(
                    "Local job persistence write failed job_id=%s operation=create error_type=%s",
                    destination.stem,
                    type(error).__name__,
                )
            raise

    def _fsync_directory(self) -> None:
        if not hasattr(os, "O_DIRECTORY"):
            return
        descriptor = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def public_job(record: dict[str, Any]) -> dict[str, Any]:
    response: dict[str, Any] = {
        "job_id": record["job_id"],
        "status": record["status"],
        "created_at": record["created_at"],
        "updated_at": record["updated_at"],
        "model": record["model"],
        "effort": record["effort"],
        "agent_count": record["agent_count"],
        "attachment_count": record["attachment_count"],
    }
    if record.get("status") == "completed":
        response["result"] = record.get("result", "")
    if record.get("last_error") and record.get("status") in {
        "failed",
        "cancelled",
        "requires_action",
        "connection_error",
    }:
        response["error"] = record["last_error"]
    return response


def job_summary(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": record["job_id"],
        "created_at": record["created_at"],
        "updated_at": record["updated_at"],
        "status": record["status"],
        "model": record["model"],
        "effort": record["effort"],
        "agent_count": record["agent_count"],
        "attachment_count": record["attachment_count"],
    }
