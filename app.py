from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from backend.config import (
    DEFAULT_AGENT_COUNT,
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    MAX_AGENT_COUNT,
    MAX_FILES,
    MAX_FILE_SIZE,
    MAX_PROMPT_BYTES,
    MIN_AGENT_COUNT,
    MODEL_CONFIG,
    SESSION_CREATION_RECOVERY_MAX_MISSES,
    STARTUP_STALE_SECONDS,
    get_settings,
)
from backend.jobs import JobStore, job_summary, normalize_job_id, public_job, utc_now
from backend.openai_service import (
    OpenAIService,
    PreparedUpload,
    RemoteFile,
    build_task_input,
    classify_openai_error,
    safe_openai_error,
    session_creation_outcome_uncertain,
)


BASE_DIR = Path(__file__).resolve().parent
logger = logging.getLogger("smac")
logger.setLevel(logging.INFO)
settings = get_settings()

app = FastAPI(title="SMAC")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")
app.state.job_store = JobStore(settings.jobs_dir)
app.state.openai_service = None


def get_job_store(request: Request) -> JobStore:
    return request.app.state.job_store


def get_openai_service(request: Request) -> OpenAIService:
    existing = request.app.state.openai_service
    if existing is not None:
        return existing
    if not settings.api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured")
    service = OpenAIService(settings.api_key)
    request.app.state.openai_service = service
    return service


def error_response(status_code: int, message: str, **extra: object) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": message, **extra},
    )


def startup_is_stale(record: dict[str, object]) -> bool:
    try:
        updated_at = datetime.fromisoformat(
            str(record.get("startup_progress_at") or record["created_at"])
        )
    except (KeyError, TypeError, ValueError):
        return False
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=UTC)
    return (datetime.now(UTC) - updated_at).total_seconds() >= STARTUP_STALE_SECONDS


def existing_run_response(record: dict[str, object]) -> JSONResponse:
    payload = public_job(record)
    if record.get("status") in {"completed", "failed", "cancelled"}:
        return JSONResponse(status_code=200, content=payload)
    if record.get("session_id") and record.get("submission_state") == "accepted":
        return JSONResponse(status_code=202, content=payload)
    if record.get("session_creation_uncertain") or record.get("session_id"):
        return JSONResponse(status_code=503, content=payload)
    # Another request may still be uploading files or creating the session.
    # This is not yet a safely accepted OpenAI run.
    return JSONResponse(status_code=409, content=payload)


def validate_submission(
    prompt: str, model: str, effort: str, agent_count: str
) -> tuple[str, str, str, int] | JSONResponse:
    clean_prompt = prompt.strip()
    if not clean_prompt:
        return error_response(400, "A prompt is required.")
    if len(clean_prompt.encode("utf-8")) > MAX_PROMPT_BYTES:
        return error_response(400, "The prompt is too large.")
    if model not in MODEL_CONFIG:
        return error_response(400, "Unsupported model.")
    if effort not in MODEL_CONFIG[model]["efforts"]:
        return error_response(400, "Unsupported reasoning effort for this model.")
    try:
        workers = int(agent_count)
    except (TypeError, ValueError):
        return error_response(400, "Agent count must be an integer from 2 to 10.")
    if not MIN_AGENT_COUNT <= workers <= MAX_AGENT_COUNT:
        return error_response(400, "Agent count must be from 2 to 10.")
    return clean_prompt, model, effort, workers


async def prepare_uploads(files: list[UploadFile]) -> list[PreparedUpload] | JSONResponse:
    if len(files) > MAX_FILES:
        return error_response(400, f"A maximum of {MAX_FILES} files is allowed.")

    prepared: list[PreparedUpload] = []
    for upload in files:
        size = upload.size
        if size is None:
            size = 0
            while chunk := await upload.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_FILE_SIZE:
                    break
            await upload.seek(0)
        if size > MAX_FILE_SIZE:
            return error_response(
                400,
                f"{upload.filename or 'A file'} exceeds the 50 MiB file limit.",
            )
        prepared.append(
            PreparedUpload(
                filename=upload.filename or "file",
                content_type=upload.content_type,
                file=upload.file,
                size=size,
            )
        )
    return prepared


async def best_effort_cleanup(
    service: OpenAIService, store: JobStore, job_id: str, file_ids: list[str]
) -> None:
    record = store.get(job_id) or {}
    logger.info(
        "OpenAI file cleanup attempt job_id=%s session_id=%s files=%s",
        job_id,
        record.get("session_id"),
        len(file_ids),
    )
    failures: list[str] = []
    for file_id in file_ids:
        try:
            await run_in_threadpool(service.delete_file, file_id)
        except Exception as error:  # Cleanup must never replace a saved result.
            failures.append(file_id)
            logger.warning(
                "OpenAI file cleanup failed job_id=%s session_id=%s file_id=%s error_type=%s",
                job_id,
                record.get("session_id"),
                file_id,
                type(error).__name__,
            )

    if failures:
        store.update(
            job_id,
            {
                "cleanup_pending_file_ids": failures,
                "cleanup_error": "One or more temporary files could not be deleted.",
            },
        )
        logger.warning(
            "OpenAI file cleanup incomplete job_id=%s session_id=%s failed=%s total=%s",
            job_id,
            record.get("session_id"),
            len(failures),
            len(file_ids),
        )
        return
    store.update(
        job_id,
        {
            "temporary_openai_file_ids": [],
            "cleanup_completed_at": utc_now(),
        },
        remove=("cleanup_pending_file_ids", "cleanup_error"),
    )
    logger.info(
        "OpenAI file cleanup completed job_id=%s session_id=%s files=%s",
        job_id,
        record.get("session_id"),
        len(file_ids),
    )


@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/run")
async def create_run(
    request: Request,
    prompt: Annotated[str, Form()] = "",
    model: Annotated[str, Form()] = DEFAULT_MODEL,
    effort: Annotated[str, Form()] = DEFAULT_EFFORT,
    agent_count: Annotated[str, Form()] = str(DEFAULT_AGENT_COUNT),
    client_job_id: Annotated[str | None, Form(alias="job_id")] = None,
    files: Annotated[list[UploadFile] | None, File()] = None,
    bracketed_files: Annotated[
        list[UploadFile] | None, File(alias="files[]")
    ] = None,
):
    validated = validate_submission(prompt, model, effort, agent_count)
    if isinstance(validated, JSONResponse):
        return validated
    clean_prompt, model, effort, workers = validated

    all_files = [*(files or []), *(bracketed_files or [])]
    prepared = await prepare_uploads(all_files)
    if isinstance(prepared, JSONResponse):
        return prepared

    if client_job_id:
        try:
            job_id = normalize_job_id(client_job_id)
        except (TypeError, ValueError):
            return error_response(400, "Invalid job ID.")
    else:
        job_id = str(uuid4())

    try:
        service = get_openai_service(request)
    except RuntimeError:
        return error_response(
            503,
            "OPENAI_API_KEY is not configured on the server.",
            status="failed",
            recoverable=False,
        )

    store = get_job_store(request)
    now = utc_now()
    idempotency_key = f"smac-{job_id}-initial"
    record = {
        "job_id": job_id,
        "session_id": None,
        "created_at": now,
        "updated_at": now,
        "status": "starting",
        "model": model,
        "effort": effort,
        "agent_count": workers,
        "attachment_count": len(prepared),
        "result": None,
        "last_error": None,
        "temporary_openai_file_ids": [],
        "workspace_paths": [],
        "idempotency_key": idempotency_key,
        "submission_state": "pending",
        "startup_phase": "uploading_files" if prepared else "creating_session",
        "startup_progress_at": now,
        # Retained only until OpenAI acknowledges the idempotent input event.
        "pending_input": clean_prompt,
    }
    record, created = store.create_if_absent(record)
    if not created:
        return existing_run_response(record)

    logger.info(
        "SMAC job created job_id=%s model=%s effort=%s workers=%s attachments=%s",
        job_id,
        model,
        effort,
        workers,
        len(prepared),
    )

    remote_files: list[RemoteFile] = []
    if prepared:
        logger.info(
            "OpenAI file upload attempt job_id=%s attachments=%s",
            job_id,
            len(prepared),
        )
    try:
        for index, upload in enumerate(prepared, start=1):
            remote_file = await run_in_threadpool(service.upload_file, upload, index)
            remote_files.append(remote_file)
            store.update(
                job_id,
                {
                    "temporary_openai_file_ids": [item.file_id for item in remote_files],
                    "workspace_paths": [item.workspace_path for item in remote_files],
                    "startup_phase": "uploading_files",
                    "startup_progress_at": utc_now(),
                },
            )
        if prepared:
            logger.info(
                "OpenAI file upload completed job_id=%s attachments=%s",
                job_id,
                len(remote_files),
            )
    except Exception as error:
        message = safe_openai_error(error)
        logger.error(
            "OpenAI file upload failed job_id=%s uploaded=%s attachments=%s category=%s error_type=%s",
            job_id,
            len(remote_files),
            len(prepared),
            classify_openai_error(error),
            type(error).__name__,
        )
        store.update(
            job_id,
            {"status": "failed", "last_error": message},
            remove=("pending_input", "startup_phase", "startup_progress_at"),
        )
        if remote_files:
            await best_effort_cleanup(
                service, store, job_id, [item.file_id for item in remote_files]
            )
        status_code = 503 if classify_openai_error(error) == "temporary" else 502
        return JSONResponse(
            status_code=status_code,
            content=public_job(store.get(job_id) or record),
        )

    task_input = build_task_input(clean_prompt, remote_files)
    store.update(
        job_id,
        {
            "pending_input": task_input,
            "startup_phase": "creating_session",
            "startup_progress_at": utc_now(),
            "session_recovery_misses": 0,
            # Persist this before the request. If its response is lost or the app
            # stops, metadata lookup can recover the one remote session.
            "session_creation_uncertain": True,
        },
    )
    logger.info(
        "OpenAI session creation attempt job_id=%s model=%s effort=%s workers=%s attachments=%s",
        job_id,
        model,
        effort,
        workers,
        len(remote_files),
    )
    try:
        session_id = await run_in_threadpool(
            service.create_session,
            job_id=job_id,
            model=model,
            effort=effort,
            agent_count=workers,
            files=remote_files,
        )
        store.update(
            job_id,
            {"session_id": session_id, "startup_phase": "submitting_input"},
            remove=("session_creation_uncertain", "session_recovery_misses"),
        )
        logger.info(
            "OpenAI session created job_id=%s session_id=%s model=%s effort=%s workers=%s attachments=%s",
            job_id,
            session_id,
            model,
            effort,
            workers,
            len(remote_files),
        )
    except Exception as error:
        message = safe_openai_error(error)
        category = classify_openai_error(error)
        logger.error(
            "OpenAI session creation failed job_id=%s model=%s effort=%s workers=%s attachments=%s category=%s error_type=%s",
            job_id,
            model,
            effort,
            workers,
            len(remote_files),
            category,
            type(error).__name__,
        )
        if session_creation_outcome_uncertain(error):
            store.update(
                job_id,
                {
                    "status": "connection_error",
                    "last_error": message,
                    "session_creation_uncertain": True,
                },
            )
            return JSONResponse(
                status_code=503,
                content=public_job(store.get(job_id) or record),
            )
        store.update(
            job_id,
            {"status": "failed", "last_error": message},
            remove=(
                "pending_input",
                "startup_phase",
                "startup_progress_at",
                "session_creation_uncertain",
                "session_recovery_misses",
            ),
        )
        if remote_files:
            await best_effort_cleanup(
                service, store, job_id, [item.file_id for item in remote_files]
            )
        return JSONResponse(
            status_code=502,
            content=public_job(store.get(job_id) or record),
        )

    try:
        await run_in_threadpool(
            service.submit_initial_input,
            session_id=session_id,
            task_input=task_input,
            idempotency_key=idempotency_key,
        )
    except Exception as error:
        category = classify_openai_error(error)
        message = safe_openai_error(error)
        logger.warning(
            "OpenAI input submission acknowledgement failed job_id=%s session_id=%s category=%s error_type=%s",
            job_id,
            session_id,
            category,
            type(error).__name__,
        )
        if category in {"temporary", "authentication"}:
            store.update(
                job_id,
                {
                    "status": "connection_error",
                    "last_error": message,
                    "submission_state": "pending",
                },
            )
            return JSONResponse(
                status_code=503,
                content=public_job(store.get(job_id) or record),
            )

        store.update(
            job_id,
            {"status": "failed", "last_error": message},
            remove=("pending_input", "startup_phase", "startup_progress_at"),
        )
        await best_effort_cleanup(
            service, store, job_id, [item.file_id for item in remote_files]
        )
        return JSONResponse(
            status_code=502,
            content=public_job(store.get(job_id) or record),
        )

    record = store.update(
        job_id,
        {
            "status": "running",
            "submission_state": "accepted",
            "last_error": None,
        },
        remove=(
            "pending_input",
            "startup_phase",
            "startup_progress_at",
            "session_creation_uncertain",
            "session_recovery_misses",
        ),
    )
    logger.info(
        "SMAC run accepted job_id=%s session_id=%s model=%s effort=%s workers=%s attachments=%s",
        job_id,
        session_id,
        model,
        effort,
        workers,
        len(remote_files),
    )
    response_code = (
        200 if record["status"] in {"completed", "failed", "cancelled"} else 202
    )
    return JSONResponse(status_code=response_code, content=public_job(record))


@app.get("/jobs/{job_id}")
async def get_job(request: Request, job_id: str):
    store = get_job_store(request)
    record = store.get(job_id)
    if record is None:
        return error_response(404, "Job not found.")
    if record["status"] in {"completed", "failed", "cancelled"}:
        return public_job(record)

    try:
        service = get_openai_service(request)
    except RuntimeError:
        logger.warning(
            "OpenAI connection unavailable job_id=%s session_id=%s phase=status_check reason=missing_api_key",
            job_id,
            record.get("session_id"),
        )
        record = store.update(
            job_id,
            {
                "status": "connection_error",
                "last_error": "OPENAI_API_KEY is not configured on the server.",
            },
        )
        return public_job(record)

    if not record.get("session_id"):
        recovery_attempt = int(record.get("session_recovery_misses", 0)) + 1
        logger.info(
            "OpenAI session recovery attempt job_id=%s attempt=%s model=%s effort=%s workers=%s attachments=%s",
            job_id,
            recovery_attempt,
            record.get("model"),
            record.get("effort"),
            record.get("agent_count"),
            record.get("attachment_count"),
        )
        try:
            recovered_session_id = await run_in_threadpool(
                service.find_session, job_id
            )
        except Exception as error:
            category = classify_openai_error(error)
            if category in {"not_found", "request"}:
                record = store.update(
                    job_id,
                    {"status": "failed", "last_error": safe_openai_error(error)},
                    remove=(
                        "pending_input",
                        "startup_phase",
                        "startup_progress_at",
                    ),
                )
                logger.error(
                    "OpenAI session recovery lookup failed job_id=%s attempt=%s category=%s error_type=%s",
                    job_id,
                    recovery_attempt,
                    category,
                    type(error).__name__,
                )
                file_ids = list(record.get("temporary_openai_file_ids", []))
                if file_ids:
                    await best_effort_cleanup(service, store, job_id, file_ids)
                    record = store.get(job_id) or record
                return public_job(record)
            logger.warning(
                "OpenAI connection unavailable job_id=%s session_id=%s phase=session_recovery attempt=%s category=%s error_type=%s",
                job_id,
                None,
                recovery_attempt,
                category,
                type(error).__name__,
            )
            record = store.update(
                job_id,
                {"status": "connection_error", "last_error": safe_openai_error(error)},
            )
            return public_job(record)
        if not recovered_session_id:
            if record.get("session_creation_uncertain"):
                recovery_misses = int(record.get("session_recovery_misses", 0)) + 1
                if recovery_misses >= SESSION_CREATION_RECOVERY_MAX_MISSES:
                    record = store.update(
                        job_id,
                        {
                            "status": "failed",
                            "last_error": "The original OpenAI session creation could not be confirmed or recovered after repeated checks. No new run was submitted.",
                            "submission_state": "abandoned",
                        },
                        remove=(
                            "pending_input",
                            "startup_phase",
                            "startup_progress_at",
                            "session_creation_uncertain",
                            "session_recovery_misses",
                        ),
                    )
                    logger.error(
                        "OpenAI session recovery abandoned job_id=%s attempts=%s model=%s effort=%s workers=%s attachments=%s",
                        job_id,
                        recovery_misses,
                        record.get("model"),
                        record.get("effort"),
                        record.get("agent_count"),
                        record.get("attachment_count"),
                    )
                    file_ids = list(record.get("temporary_openai_file_ids", []))
                    if file_ids:
                        await best_effort_cleanup(service, store, job_id, file_ids)
                        record = store.get(job_id) or record
                    return public_job(record)
                record = store.update(
                    job_id,
                    {
                        "status": "connection_error",
                        "last_error": "Session creation was not acknowledged. Recovery will be retried without creating a duplicate session.",
                        "session_recovery_misses": recovery_misses,
                    },
                )
                logger.info(
                    "OpenAI session recovery miss job_id=%s attempt=%s limit=%s",
                    job_id,
                    recovery_misses,
                    SESSION_CREATION_RECOVERY_MAX_MISSES,
                )
                return public_job(record)
            if startup_is_stale(record):
                interrupted_phase = record.get("startup_phase")
                record = store.update(
                    job_id,
                    {
                        "status": "failed",
                        "last_error": "The server stopped before OpenAI accepted this job. Submit it again.",
                    },
                    remove=(
                        "pending_input",
                        "startup_phase",
                        "startup_progress_at",
                    ),
                )
                logger.error(
                    "SMAC setup interrupted before acceptance job_id=%s phase=%s attachments=%s",
                    job_id,
                    interrupted_phase,
                    record.get("attachment_count"),
                )
                file_ids = list(record.get("temporary_openai_file_ids", []))
                if file_ids:
                    await best_effort_cleanup(service, store, job_id, file_ids)
                    record = store.get(job_id) or record
                return public_job(record)
            return public_job(record)
        record = store.update(
            job_id,
            {
                "session_id": recovered_session_id,
                "status": "starting",
                "startup_phase": "submitting_input",
            },
            remove=("session_creation_uncertain", "session_recovery_misses"),
        )
        logger.info(
            "OpenAI session recovered job_id=%s session_id=%s attempt=%s",
            job_id,
            recovered_session_id,
            recovery_attempt,
        )

    try:
        previous_local_status = record.get("status")
        previous_remote_session_status = record.get("last_remote_session_status")
        previous_remote_turn_status = record.get("last_remote_turn_status")
        snapshot = await run_in_threadpool(
            service.inspect_session, record["session_id"]
        )
        if previous_local_status == "connection_error":
            logger.info(
                "OpenAI connection restored job_id=%s session_id=%s",
                job_id,
                record["session_id"],
            )
        if (
            previous_remote_session_status != snapshot.remote_session_status
            or previous_remote_turn_status != snapshot.remote_turn_status
        ):
            logger.info(
                "OpenAI remote state transition job_id=%s session_id=%s session_state=%s->%s turn_state=%s->%s",
                job_id,
                record["session_id"],
                previous_remote_session_status,
                snapshot.remote_session_status,
                previous_remote_turn_status,
                snapshot.remote_turn_status,
            )

        if record.get("submission_state") == "pending":
            if snapshot.has_turn:
                record = store.update(
                    job_id,
                    {"submission_state": "accepted"},
                    remove=(
                        "pending_input",
                        "startup_phase",
                        "startup_progress_at",
                    ),
                )
            elif snapshot.status in {"failed", "cancelled", "requires_action"}:
                record = store.update(
                    job_id,
                    {"submission_state": "ended"},
                    remove=(
                        "pending_input",
                        "startup_phase",
                        "startup_progress_at",
                    ),
                )
            elif record.get("pending_input"):
                logger.info(
                    "OpenAI input recovery attempt job_id=%s session_id=%s",
                    job_id,
                    record["session_id"],
                )
                await run_in_threadpool(
                    service.submit_initial_input,
                    session_id=record["session_id"],
                    task_input=record["pending_input"],
                    idempotency_key=record["idempotency_key"],
                )
                record = store.update(
                    job_id,
                    {
                        "status": "running",
                        "submission_state": "accepted",
                        "last_error": None,
                    },
                    remove=(
                        "pending_input",
                        "startup_phase",
                        "startup_progress_at",
                    ),
                )
                logger.info(
                    "OpenAI input recovery completed job_id=%s session_id=%s",
                    job_id,
                    record["session_id"],
                )
                return public_job(record)
            else:
                record = store.update(
                    job_id,
                    {
                        "status": "failed",
                        "last_error": "The saved job is missing its pending input.",
                        "submission_state": "ended",
                    },
                    remove=("startup_phase", "startup_progress_at"),
                )
                file_ids = list(record.get("temporary_openai_file_ids", []))
                if file_ids:
                    await best_effort_cleanup(service, store, job_id, file_ids)
                    record = store.get(job_id) or record
                return public_job(record)

        changes = {
            "status": snapshot.status,
            "last_error": snapshot.error,
            "last_remote_session_status": snapshot.remote_session_status,
            "last_remote_turn_status": snapshot.remote_turn_status,
        }
        if snapshot.status == "completed":
            changes["result"] = snapshot.result
            changes["completed_at"] = utc_now()
        record = store.update(job_id, changes)

        if snapshot.status == "completed":
            # Keep the Agents session for recovery/audit; only temporary Files API
            # uploads are removed after the final answer is durable locally.
            logger.info(
                "SMAC run completed job_id=%s session_id=%s model=%s effort=%s workers=%s attachments=%s",
                job_id,
                record.get("session_id"),
                record.get("model"),
                record.get("effort"),
                record.get("agent_count"),
                record.get("attachment_count"),
            )
            file_ids = list(record.get("temporary_openai_file_ids", []))
            if file_ids:
                await best_effort_cleanup(service, store, job_id, file_ids)
                record = store.get(job_id) or record
        elif snapshot.status in {"failed", "cancelled"}:
            logger.warning(
                "SMAC run terminal remote failure job_id=%s session_id=%s status=%s session_state=%s turn_state=%s",
                job_id,
                record.get("session_id"),
                snapshot.status,
                snapshot.remote_session_status,
                snapshot.remote_turn_status,
            )
            file_ids = list(record.get("temporary_openai_file_ids", []))
            if file_ids:
                await best_effort_cleanup(service, store, job_id, file_ids)
                record = store.get(job_id) or record
        return public_job(record)
    except Exception as error:
        category = classify_openai_error(error)
        message = safe_openai_error(error)
        if category in {"not_found", "request"}:
            record = store.update(
                job_id,
                {"status": "failed", "last_error": message},
                remove=(
                    "pending_input",
                    "startup_phase",
                    "startup_progress_at",
                ),
            )
            logger.error(
                "OpenAI job recovery failed job_id=%s session_id=%s category=%s error_type=%s",
                job_id,
                record.get("session_id"),
                category,
                type(error).__name__,
            )
            file_ids = list(record.get("temporary_openai_file_ids", []))
            if file_ids:
                await best_effort_cleanup(service, store, job_id, file_ids)
                record = store.get(job_id) or record
            return public_job(record)

        logger.warning(
            "OpenAI connection unavailable job_id=%s session_id=%s phase=status_check category=%s error_type=%s",
            job_id,
            record.get("session_id"),
            category,
            type(error).__name__,
        )
        record = store.update(
            job_id,
            {
                "status": "connection_error",
                "last_error": message,
            },
        )
        return public_job(record)


@app.get("/jobs")
async def list_jobs(request: Request):
    store = get_job_store(request)
    return [job_summary(record) for record in store.recent(limit=20)]
