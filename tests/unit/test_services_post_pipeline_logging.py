"""Structured log events for pipeline outcomes and Loki-friendly alerting."""

import logging
from datetime import date
from unittest.mock import AsyncMock, MagicMock

from app.models import Post, Protocol
from app.services import post_pipeline as post_pipeline_module
from app.services.post_pipeline import (
    PostPipeline,
    _log_post_failed,
    _log_post_ready,
    _log_protocol_processed,
)

LOGGER_NAME = post_pipeline_module.__name__


def _protocol(**overrides) -> Protocol:
    values = {
        "id": 7,
        "session_date": date(2024, 1, 15),
        "title": "Gemeinderat",
        "getfile_id": 101,
        "pdf_text": "TOP 1 Haushalt",
        "processed": True,
    }
    values.update(overrides)
    return Protocol(**values)


def _post(**overrides) -> Post:
    values = {
        "id": 11,
        "protocol_id": 7,
        "post_type": "summary",
        "slug": "summary",
        "post_index": 0,
        "title": "Was der Rat in Rosdorf entschieden hat",
        "status": "ready",
    }
    values.update(overrides)
    return Post(**values)


def _messages(caplog, event: str) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == LOGGER_NAME
        and record.getMessage().startswith(f"event={event} ")
    ]


def test_post_ready_event_contains_alert_fields(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        _log_post_ready(_post())

    assert _messages(caplog, "post_ready") == [
        "event=post_ready protocol_id=7 post_id=11 post_type=summary "
        "slug=summary title='Was der Rat in Rosdorf entschieden hat'"
    ]


def test_post_failed_event_contains_step_and_error(caplog):
    post = _post(
        status="failed",
        failed_step="image_generation",
        error="provider timeout",
    )

    with caplog.at_level(logging.ERROR, logger=LOGGER_NAME):
        _log_post_failed(post)

    assert _messages(caplog, "post_failed") == [
        "event=post_failed protocol_id=7 post_id=11 post_type=summary "
        "slug=summary failed_step=image_generation error='provider timeout'"
    ]


def test_protocol_processed_event_counts_all_terminal_statuses(caplog):
    posts = [
        _post(id=1, status="ready", post_index=0),
        _post(id=2, post_type="topic", slug="haushalt", status="failed", post_index=1),
        _post(id=3, post_type="topic", slug="radweg", status="draft", post_index=2),
    ]

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        _log_protocol_processed(_protocol(), "ready", posts)

    assert _messages(caplog, "protocol_processed") == [
        "event=protocol_processed protocol_id=7 plan_status=ready "
        "ready=1 failed=1 draft=1 processed=True"
    ]


async def test_commit_post_outcome_logs_ready_and_failed_posts(caplog):
    pipeline = PostPipeline(MagicMock(), output_dir="/tmp/unused")
    pipeline._load_protocol = AsyncMock(return_value=_protocol())
    pipeline.recompute_processed = AsyncMock(return_value=True)
    session = AsyncMock()

    ready = _post(id=11, status="ready")
    failed = _post(
        id=12,
        post_type="topic",
        slug="haushalt",
        post_index=1,
        status="failed",
        failed_step="writer",
        error="writer returned bad JSON",
    )

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        await pipeline._commit_post_outcome(session, ready)
        await pipeline._commit_post_outcome(session, failed)

    assert session.commit.await_count == 2
    assert _messages(caplog, "post_ready") == [
        "event=post_ready protocol_id=7 post_id=11 post_type=summary "
        "slug=summary title='Was der Rat in Rosdorf entschieden hat'"
    ]
    assert _messages(caplog, "post_failed") == [
        "event=post_failed protocol_id=7 post_id=12 post_type=topic "
        "slug=haushalt failed_step=writer error='writer returned bad JSON'"
    ]


async def test_commit_and_result_logs_protocol_summary(caplog):
    pipeline = PostPipeline(MagicMock(), output_dir="/tmp/unused")
    pipeline.recompute_processed = AsyncMock(return_value=True)
    protocol = _protocol()
    posts = [
        _post(id=1, status="ready", post_index=0),
        _post(
            id=2,
            post_type="topic",
            slug="haushalt",
            post_index=1,
            status="failed",
            failed_step="caption",
            error="caption failed",
        ),
    ]

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        result = await pipeline._commit_and_result(
            protocol, AsyncMock(), "ready", posts
        )

    assert result.protocol_id == 7
    assert _messages(caplog, "protocol_processed") == [
        "event=protocol_processed protocol_id=7 plan_status=ready "
        "ready=1 failed=1 draft=0 processed=True"
    ]
