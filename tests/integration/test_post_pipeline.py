"""End-to-end ticket-03/04/05 behaviour against a real PostgreSQL schema."""

import io
import logging
from datetime import date

import httpx
import pytest
from PIL import Image
from sqlalchemy import select

from app.core.config import OPENROUTER_IMAGE_MODEL
from app.core.post_models import (
    CaptionDraft,
    EditorialPlan,
    FactCheckResult,
    SummaryBrief,
    SummaryDraft,
    TopicBrief,
    TopicDraft,
    TopicVisualPrompts,
    VisualPrompts,
)
from app.database import get_db
from app.main import app
from app.models import EditorialPlan as EditorialPlanRow
from app.models import Post, PostAsset, PostSlide, Protocol
from app.services.caption_writer import CAPTION_FIRST_LINE
from app.services.image_generation import COVER_SATIRE_SUFFIX, IMAGE_STYLE_SUFFIX
from app.services.llm_client import LLMAuthenticationError, LLMSchemaError
from app.services.post_pipeline import PostPipeline
from app.services.slide_composer import compose_topic_slides
from tests.support.fake_llm import FakeLLMClient

pytestmark = pytest.mark.integration

PROTOCOL_TEXT = (
    "TOP 1 Begrüßung\n"
    "Der Vorsitzende eröffnet die Sitzung.\n"
    "\n"
    "TOP 2 Haushalt\n"
    "Der Rat beschließt den Haushalt einstimmig.\n"
    "Die Verwaltung zahlt die Mittel im Frühjahr aus.\n"
    "\n"
    "TOP 3 Radweg\n"
    "Der Radweg an der Hauptstraße wird im Sommer gebaut.\n"
)

SUMMARY_ANCHOR_1 = "Der Rat beschließt den Haushalt einstimmig."
SUMMARY_ANCHOR_2 = "Der Radweg an der Hauptstraße wird im Sommer gebaut."


def _plan(
    *,
    summary_anchors: list[str] | None = None,
    topic_briefs: list[TopicBrief] | None = None,
) -> EditorialPlan:
    return EditorialPlan(
        summary_focus="Haushalt und Radweg",
        summary_title="Was der Rat in Rosdorf entschieden hat",
        summary_briefs=[
            SummaryBrief(
                point="Der Haushalt wurde einstimmig beschlossen.",
                relevance="Die Mittel sind für alle Ortsteile wichtig.",
                source_anchors=summary_anchors or [SUMMARY_ANCHOR_1],
            ),
            SummaryBrief(
                point="Der Radweg an der Hauptstraße wird gebaut.",
                relevance="Das verbessert die Verbindung im Ort.",
                source_anchors=[SUMMARY_ANCHOR_2],
            ),
        ],
        topic_briefs=topic_briefs
        if topic_briefs is not None
        else [
            TopicBrief(
                slug="haushalt",
                title="Haushalt beschlossen",
                focus="Die wichtigsten Posten",
                relevance="Die Entscheidung betrifft alle Ortsteile.",
                source_anchors=[SUMMARY_ANCHOR_1],
            ),
            TopicBrief(
                slug="radweg",
                title="Radweg kommt im Sommer",
                focus="Der neue Weg an der Hauptstraße",
                relevance="Bessere Verbindung für den Alltag.",
                source_anchors=[SUMMARY_ANCHOR_2],
            ),
        ],
    )


async def _add_protocol(
    session, *, title: str = "Gemeinderat", getfile_id: int = 1
) -> Protocol:
    protocol = Protocol(
        session_date=date(2024, 1, 15),
        title=title,
        getfile_id=getfile_id,
        pdf_text=PROTOCOL_TEXT,
    )
    session.add(protocol)
    await session.flush()
    return protocol


def _summary_draft(plan: EditorialPlan) -> SummaryDraft:
    points = []
    for index, brief in enumerate(plan.summary_briefs, start=1):
        body = (
            f"Zum Punkt {index} hat der Rat beraten und entschieden. "
            "Die Verwaltung setzt die Mittel im Frühjahr um. "
            "Das betrifft alle Ortsteile gleichermaßen."
        )
        points.append(
            {
                "kicker": f"Thema{index}",
                "heading": brief.point,
                "body": body[:120].ljust(120, "x"),
            }
        )
    return SummaryDraft(cover_title=plan.summary_title, points=points)


def _cover_png_bytes() -> bytes:
    image = Image.new("RGB", (540, 960), (80, 120, 100))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _topic_paragraph(
    seed: str = (
        "Der Rat hat zu diesem Thema beraten und eine Entscheidung getroffen. "
        "Die Verwaltung setzt die Mittel im Frühjahr um."
    ),
    length: int = 700,
) -> str:
    text = ""
    while len(text) < length:
        text = f"{text} {seed}".strip()
    if len(text) > length:
        text = text[:length].rsplit(" ", 1)[0]
    return text.rstrip(" ,;") + "."


def _topic_draft(brief: TopicBrief, *, short: bool = False) -> TopicDraft:
    title = f"{brief.title}: Was der Rat in Rosdorf entschieden hat"[:100]
    if short:
        return TopicDraft(
            title=title,
            sections=[
                {
                    "h2": f"Der Rat hat zu {brief.slug} entschieden",
                    "paragraphs": ["Kurz."],
                },
                {
                    "h2": f"Was jetzt für {brief.slug} passiert",
                    "paragraphs": ["Auch kurz."],
                },
            ],
        )
    return TopicDraft(
        title=title,
        sections=[
            {
                "h2": f"Der Rat hat zu {brief.slug} entschieden",
                "paragraphs": [_topic_paragraph()],
            },
            {
                "h2": f"Was jetzt für {brief.slug} passiert",
                "paragraphs": [_topic_paragraph()],
            },
        ],
    )


def _script_summary_success(
    fake: FakeLLMClient,
    *,
    plan: EditorialPlan,
    fact_checks: list[object] | None = None,
) -> None:
    fake.script_json("summary_writer", _summary_draft(plan))
    fake.script_json(
        "summary_fact_check",
        *(fact_checks or [FactCheckResult(issues=[])]),
    )
    fake.script_json(
        "caption_writer",
        CaptionDraft(body="Der Rat hat wichtige Entscheidungen getroffen."),
    )
    fake.script_json(
        "summary_visual_prompts",
        VisualPrompts(cover_prompt="Weite, ruhige Szene am Ortsrand."),
    )
    fake.script_image("summary_cover", _cover_png_bytes())


def _script_topic_visuals(
    fake: FakeLLMClient, drafts: list[TopicDraft]
) -> None:
    for draft in drafts:
        composition = compose_topic_slides(draft)
        content_count = len(composition.slides) - 1
        pair_count = content_count // 2
        fake.script_json(
            "topic_visual_prompts",
            TopicVisualPrompts(
                cover_prompt=f"Cover für {draft.title}",
                artwork_prompts=[
                    f"Paar {index} für {draft.title}"
                    for index in range(1, pair_count + 1)
                ],
                single_prompt=(
                    f"Single strip für {draft.title}"
                    if content_count % 2
                    else None
                ),
            ),
        )
        fake.script_image("topic_cover", _cover_png_bytes())
        if pair_count:
            fake.script_image(
                "topic_pair_art", *[_cover_png_bytes() for _ in range(pair_count)]
            )
        if content_count % 2:
            fake.script_image("topic_single_art", _cover_png_bytes())


def _script_topics_success(
    fake: FakeLLMClient,
    *,
    plan: EditorialPlan,
    drafts: list[TopicDraft] | None = None,
) -> None:
    drafts = drafts or [_topic_draft(brief) for brief in plan.topic_briefs]
    fake.script_json("topic_writer", *drafts)
    fake.script_json(
        "topic_fact_check",
        *[FactCheckResult(issues=[]) for _ in plan.topic_briefs],
    )
    fake.script_json(
        "caption_writer",
        *[
            CaptionDraft(body=f"Thema {index} im Überblick")
            for index in range(1, len(plan.topic_briefs) + 1)
        ],
    )
    _script_topic_visuals(fake, drafts)


async def _run(
    session,
    tmp_path,
    *,
    plan: EditorialPlan | None = None,
    title: str = "Gemeinderat",
    fake: FakeLLMClient | None = None,
    script_summary: bool = True,
    script_topics: bool = True,
):
    fake = fake or FakeLLMClient()
    if plan is not None:
        fake.script_json("planner", plan)
        if script_summary:
            _script_summary_success(fake, plan=plan)
        if script_topics:
            _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(session, title=title)
    pipeline = PostPipeline(fake, output_dir=tmp_path)
    result = await pipeline.run(protocol, session)
    return protocol, result, fake


async def _posts(session, protocol: Protocol) -> list[Post]:
    result = await session.execute(
        select(Post)
        .where(Post.protocol_id == protocol.id)
        .order_by(Post.post_index)
    )
    return list(result.scalars().all())


async def _plan_row(session, protocol: Protocol) -> EditorialPlanRow:
    result = await session.execute(
        select(EditorialPlanRow).where(EditorialPlanRow.protocol_id == protocol.id)
    )
    return result.scalar_one()


async def _slides(session, post: Post) -> list[PostSlide]:
    result = await session.execute(
        select(PostSlide)
        .where(PostSlide.post_id == post.id)
        .order_by(PostSlide.slide_index)
    )
    return list(result.scalars().all())


async def _assets(session, post: Post) -> list[PostAsset]:
    result = await session.execute(
        select(PostAsset)
        .where(PostAsset.post_id == post.id)
        .order_by(PostAsset.id)
    )
    return list(result.scalars().all())


def _event_messages(caplog, event: str) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "app.services.post_pipeline"
        and record.getMessage().startswith(f"event={event} ")
    ]


async def test_pipeline_logs_ready_posts_and_protocol_summary(
    postgres_session, tmp_path, caplog
):
    plan = _plan()
    caplog.set_level(logging.INFO, logger="app.services.post_pipeline")

    protocol, _, _ = await _run(postgres_session, tmp_path, plan=plan)

    posts = await _posts(postgres_session, protocol)
    ready_events = _event_messages(caplog, "post_ready")
    assert len(ready_events) == len(posts) == 3
    for post in posts:
        assert any(
            f"protocol_id={protocol.id}" in event
            and f"post_id={post.id}" in event
            and f"post_type={post.post_type}" in event
            and f"slug={post.slug}" in event
            for event in ready_events
        )

    assert _event_messages(caplog, "protocol_processed") == [
        f"event=protocol_processed protocol_id={protocol.id} "
        "plan_status=ready ready=3 failed=0 draft=0 processed=True"
    ]


async def test_pipeline_logs_failed_post_and_protocol_summary(
    postgres_session, tmp_path, caplog
):
    plan = _plan()
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [
                LLMSchemaError("first writer failure"),
                LLMSchemaError("second writer failure"),
            ],
        }
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    caplog.set_level(logging.INFO, logger="app.services.post_pipeline")

    await PostPipeline(fake, output_dir=tmp_path).run(
        protocol, postgres_session
    )

    summary, _, _ = await _posts(postgres_session, protocol)
    assert summary.status == "failed"
    assert summary.failed_step == "writer"

    failed_events = _event_messages(caplog, "post_failed")
    assert len(failed_events) == 1
    assert failed_events[0].startswith(
        f"event=post_failed protocol_id={protocol.id} post_id={summary.id} "
        "post_type=summary slug=summary failed_step=writer error="
    )
    assert "second writer failure" in failed_events[0]
    assert len(_event_messages(caplog, "post_ready")) == 2
    assert _event_messages(caplog, "protocol_processed") == [
        f"event=protocol_processed protocol_id={protocol.id} "
        "plan_status=ready ready=2 failed=1 draft=0 processed=True"
    ]


async def test_planner_failure_logs_protocol_summary_without_posts(
    postgres_session, tmp_path, caplog
):
    fake = FakeLLMClient(
        json_responses={"planner": [LLMSchemaError("planner returned bad JSON")]}
    )
    protocol = await _add_protocol(postgres_session)
    caplog.set_level(logging.INFO, logger="app.services.post_pipeline")

    result = await PostPipeline(fake, output_dir=tmp_path).run(
        protocol, postgres_session
    )

    assert result.plan_status == "failed"
    assert _event_messages(caplog, "post_ready") == []
    assert _event_messages(caplog, "post_failed") == []
    assert _event_messages(caplog, "protocol_processed") == [
        f"event=protocol_processed protocol_id={protocol.id} "
        "plan_status=failed ready=0 failed=0 draft=0 processed=False"
    ]


async def test_pipeline_persists_summary_content_slides_caption_and_alt_texts(
    postgres_session, tmp_path
):
    plan = _plan()
    protocol, result, fake = await _run(postgres_session, tmp_path, plan=plan)

    plan_row = await _plan_row(postgres_session, protocol)
    posts = await _posts(postgres_session, protocol)

    assert plan_row.status == "ready"
    assert plan_row.failed_step is None
    assert plan_row.error is None
    assert plan_row.generator_version == "post-pipeline-v1"
    assert plan_row.plan_json["summary_title"] == plan.summary_title
    assert len(plan_row.plan_json["topic_briefs"]) == 2

    assert [(post.post_type, post.slug, post.post_index) for post in posts] == [
        ("summary", "summary", 0),
        ("topic", "haushalt", 1),
        ("topic", "radweg", 2),
    ]
    assert [post.title for post in posts] == [
        _summary_draft(plan).cover_title,
        _topic_draft(plan.topic_briefs[0]).title,
        _topic_draft(plan.topic_briefs[1]).title,
    ]
    assert [post.status for post in posts] == ["ready", "ready", "ready"]
    assert [post.failed_step for post in posts] == [None, None, None]
    assert {post.generator_version for post in posts} == {"post-pipeline-v1"}

    summary = posts[0]
    draft = summary.content_json["draft"]
    assert draft["cover_title"] == plan.summary_title
    assert len(draft["points"]) == 2
    assert summary.content_json["excerpts"]
    assert any(
        "Der Rat beschließt den Haushalt" in excerpt["excerpt"]
        for excerpt in summary.content_json["excerpts"]
    )
    assert summary.content_markdown.startswith(f"# {plan.summary_title}")
    assert summary.slide_plan_json["family"] == "summary"
    assert summary.slide_plan_json["body_size"] in (42, 39, 36)
    assert len(summary.slide_plan_json["cards"]) == 2
    assert len(summary.alt_text_json) == 3
    assert all(summary.alt_text_json)

    assert summary.caption.startswith(f"{CAPTION_FIRST_LINE}\n")
    assert "Gemeinderat Rosdorf" in summary.caption
    assert "15.01.2024" in summary.caption
    assert "Ratsprotokoll vom 15.01.2024" in summary.caption
    assert "getfile.asp?id=1" in summary.caption
    assert summary.fact_check_json == {
        "passed": True,
        "checked": True,
        "issues": [],
        "repaired": False,
        "repair_attempts": 0,
    }

    slides = await _slides(postgres_session, summary)
    assert [(slide.slide_index, slide.slide_type) for slide in slides] == [
        (1, "cover"),
        (2, "heading"),
        (3, "heading"),
    ]
    assert slides[0].label == "SITZUNG KOMPAKT"
    assert slides[0].headline == plan.summary_title
    assert slides[0].body is None
    assert slides[1].label == draft["points"][0]["kicker"]
    assert slides[1].headline == draft["points"][0]["heading"]
    assert slides[1].body == draft["points"][0]["body"]
    assert slides[1].pair_index is None
    assert all(slide.alt_text for slide in slides)

    assets = await _assets(postgres_session, summary)
    assert len(assets) == 1
    cover_asset = assets[0]
    assert cover_asset.role == "cover"
    assert cover_asset.status == "ready"
    assert cover_asset.error is None
    assert cover_asset.model == OPENROUTER_IMAGE_MODEL
    assert cover_asset.prompt == (
        f"Weite, ruhige Szene am Ortsrand.\n\n"
        f"{COVER_SATIRE_SUFFIX}\n\n{IMAGE_STYLE_SUFFIX}"
    )
    assert cover_asset.path is not None
    assert cover_asset.path.endswith("summary-2024-01-15-story-01.png")
    output_folder = tmp_path / "240115_gemeinderat"
    assert sorted(path.name for path in output_folder.iterdir()) == [
        "caption-summary-summary.txt",
        "summary-2024-01-15-story-01.png",
        "summary-2024-01-15-story-02.png",
        "summary-2024-01-15-story-03.png",
        "topic-haushalt",
        "topic-radweg",
    ]
    assert (
        output_folder / "caption-summary-summary.txt"
    ).read_text(encoding="utf-8") == summary.caption
    for slug in ("haushalt", "radweg"):
        topic_folder = output_folder / f"topic-{slug}"
        assert sorted(path.name for path in topic_folder.iterdir()) == [
            f"caption-topic-{slug}.txt",
            "topic-2024-01-15-01.png",
            "topic-2024-01-15-02.png",
            "topic-2024-01-15-03.png",
            "topic-2024-01-15-04.png",
            "topic-2024-01-15-05.png",
        ]

    haushalt = posts[1]
    assert haushalt.content_json["draft"]["title"]
    assert haushalt.content_json["draft"]["sections"]
    assert haushalt.content_json["excerpts"][0]["anchor"] == SUMMARY_ANCHOR_1
    assert haushalt.content_markdown.startswith("# ")
    assert haushalt.slide_plan_json["family"] == "topic"
    assert haushalt.caption.startswith(f"{CAPTION_FIRST_LINE}\n")
    assert all(haushalt.alt_text_json)
    haushalt_slides = await _slides(postgres_session, haushalt)
    assert haushalt_slides[0].slide_type == "cover"
    assert haushalt_slides[0].label == "IM FOKUS"
    assert haushalt_slides[1].slide_type == "heading"
    assert haushalt_slides[1].pair_index == 1
    assert [slide.slide_index for slide in haushalt_slides] == list(
        range(1, len(haushalt_slides) + 1)
    )
    haushalt_assets = await _assets(postgres_session, haushalt)
    assert [asset.role for asset in haushalt_assets] == [
        "cover",
        "pair_1",
        "pair_2",
    ]
    assert all(asset.path for asset in haushalt_assets)
    assert all(
        asset.prompt.endswith(IMAGE_STYLE_SUFFIX) for asset in haushalt_assets
    )
    assert [asset.prompt for asset in haushalt_assets] == [
        call.prompt for call in fake.image_calls[1:4]
    ]
    assert fake.calls_for("summary_cover")[0].prompt == cover_asset.prompt
    assert all(
        call.prompt.endswith(IMAGE_STYLE_SUFFIX) for call in fake.image_calls
    )
    assert haushalt_assets[0].path.endswith(
        "topic-haushalt/topic-2024-01-15-01.png"
    )

    assert result.plan_status == "ready"
    assert [post.status for post in result.posts] == ["ready", "ready", "ready"]
    assert protocol.processed is True

    assert [call.role for call in fake.calls] == [
        "planner",
        "summary_writer",
        "summary_fact_check",
        "caption_writer",
        "summary_visual_prompts",
        "summary_cover",
        "summary_cover_artifact_check",
        "topic_writer",
        "topic_fact_check",
        "caption_writer",
        "topic_kicker_choice",
        "topic_kicker_choice",
        "topic_visual_prompts",
        "topic_cover",
        "topic_cover_artifact_check",
        "topic_pair_art",
        "topic_pair_art_artifact_check",
        "topic_pair_art",
        "topic_pair_art_artifact_check",
        "topic_writer",
        "topic_fact_check",
        "caption_writer",
        "topic_kicker_choice",
        "topic_kicker_choice",
        "topic_visual_prompts",
        "topic_cover",
        "topic_cover_artifact_check",
        "topic_pair_art",
        "topic_pair_art_artifact_check",
        "topic_pair_art",
        "topic_pair_art_artifact_check",
    ]
    assert PROTOCOL_TEXT in fake.calls[0].prompt
    summary_fact_check_calls = fake.calls_for("summary_fact_check")
    topic_fact_check_calls = fake.calls_for("topic_fact_check")
    assert len(summary_fact_check_calls) == 1
    assert len(topic_fact_check_calls) == 2
    assert PROTOCOL_TEXT in summary_fact_check_calls[0].prompt
    for brief in plan.summary_briefs:
        assert brief.point in summary_fact_check_calls[0].prompt
    for brief, call in zip(plan.topic_briefs, topic_fact_check_calls):
        assert PROTOCOL_TEXT in call.prompt
        assert brief.focus in call.prompt
    other_calls = [
        call
        for call in fake.calls[1:]
        if call.role not in {"summary_fact_check", "topic_fact_check"}
    ]
    for call in other_calls:
        assert PROTOCOL_TEXT not in call.prompt
    assert "Die wichtigsten Posten" not in fake.calls[1].prompt
    visual_prompt_calls = fake.calls_for("summary_visual_prompts")
    assert len(visual_prompt_calls) == 1
    assert PROTOCOL_TEXT not in visual_prompt_calls[0].prompt
    assert "Die wichtigsten Posten" not in visual_prompt_calls[0].prompt
    assert SUMMARY_ANCHOR_1 not in visual_prompt_calls[0].prompt
    assert fake.image_calls[0].aspect_ratio == "9:16"
    assert all(call.aspect_ratio == "4:5" for call in fake.image_calls[1:])

    # The summary content is visible through the ticket-02 read API.
    async def override_get_db():
        yield postgres_session

    app.dependency_overrides[get_db] = override_get_db
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            list_response = await client.get(f"/api/protocols/{protocol.id}/posts")
            summary_response = await client.get(f"/api/posts/{summary.id}")
            detail_response = await client.get(f"/api/posts/{haushalt.id}")
    finally:
        app.dependency_overrides.clear()

    assert list_response.status_code == 200
    listed = list_response.json()
    assert [post["slug"] for post in listed] == ["summary", "haushalt", "radweg"]
    assert [post["status"] for post in listed] == ["ready", "ready", "ready"]

    assert summary_response.status_code == 200
    summary_detail = summary_response.json()
    assert summary_detail["content_json"]["draft"]["cover_title"] == plan.summary_title
    assert summary_detail["content_markdown"].startswith(f"# {plan.summary_title}")
    assert summary_detail["slide_plan_json"]["body_size"] in (42, 39, 36)
    assert summary_detail["caption"].startswith(CAPTION_FIRST_LINE)
    assert summary_detail["fact_check_json"]["passed"] is True
    assert len(summary_detail["slides"]) == 3
    assert [slide["slide_index"] for slide in summary_detail["slides"]] == [1, 2, 3]
    assert summary_detail["alt_text_json"] == [
        slide["alt_text"] for slide in summary_detail["slides"]
    ]
    assert len(summary_detail["assets"]) == 1
    assert summary_detail["assets"][0]["role"] == "cover"
    assert summary_detail["assets"][0]["status"] == "ready"
    assert summary_detail["assets"][0]["path"] == cover_asset.path
    assert (
        summary_detail["assets"][0]["model"] == OPENROUTER_IMAGE_MODEL
    )

    assert detail_response.status_code == 200
    detail = detail_response.json()
    assert detail["title"] == _topic_draft(plan.topic_briefs[0]).title
    assert detail["content_json"]["draft"]["sections"]
    assert detail["content_json"]["excerpts"][0]["anchor"] == SUMMARY_ANCHOR_1
    assert detail["content_markdown"].startswith("# ")
    assert detail["slide_plan_json"]["family"] == "topic"
    assert detail["caption"].startswith(CAPTION_FIRST_LINE)
    assert len(detail["slides"]) == len(detail["alt_text_json"])


class _CustomImageModelFake(FakeLLMClient):
    """Fake client that exposes the image model the real adapter reports."""

    image_model = "custom/image-model-v1"


async def test_post_title_follows_the_written_draft_not_the_planner_title(
    postgres_session, tmp_path
):
    plan = _plan()
    summary_draft = _summary_draft(plan)
    summary_draft.cover_title = "Haushalt"
    topic_drafts = [_topic_draft(brief) for brief in plan.topic_briefs]

    fake = FakeLLMClient()
    fake.script_json("planner", plan)
    fake.script_json("summary_writer", summary_draft)
    fake.script_json("summary_fact_check", FactCheckResult(issues=[]))
    fake.script_json("caption_writer", CaptionDraft(body="Summary caption"))
    fake.script_json(
        "summary_visual_prompts",
        VisualPrompts(cover_prompt="Weite, ruhige Szene am Ortsrand."),
    )
    fake.script_image("summary_cover", _cover_png_bytes())
    _script_topics_success(fake, plan=plan, drafts=topic_drafts)

    protocol = await _add_protocol(postgres_session)
    await PostPipeline(fake, output_dir=tmp_path).run(
        protocol, postgres_session
    )

    posts = await _posts(postgres_session, protocol)
    assert [post.title for post in posts] == [
        summary_draft.cover_title,
        topic_drafts[0].title,
        topic_drafts[1].title,
    ]


async def test_assets_record_the_injected_clients_image_model(
    postgres_session, tmp_path
):
    plan = _plan()
    fake = _CustomImageModelFake()
    protocol, _, _ = await _run(
        postgres_session, tmp_path, plan=plan, fake=fake
    )

    posts = await _posts(postgres_session, protocol)
    asset_models = {
        asset.model
        for post in posts
        for asset in await _assets(postgres_session, post)
    }
    assert asset_models == {"custom/image-model-v1"}


async def test_unknown_organ_fails_every_planned_post_but_keeps_the_plan(
    postgres_session, tmp_path, caplog
):
    caplog.set_level(logging.INFO, logger="app.services.post_pipeline")
    protocol, result, _ = await _run(
        postgres_session, tmp_path, plan=_plan(), title="Unbekanntes Gremium"
    )

    plan_row = await _plan_row(postgres_session, protocol)
    posts = await _posts(postgres_session, protocol)

    assert plan_row.status == "ready"
    assert plan_row.failed_step is None
    assert [post.status for post in posts] == ["failed", "failed", "failed"]
    assert [post.failed_step for post in posts] == ["organ", "organ", "organ"]
    assert all("Unknown organ" in post.error for post in posts)
    assert [post.status for post in result.posts] == ["failed", "failed", "failed"]

    failed_events = _event_messages(caplog, "post_failed")
    assert len(failed_events) == 3
    for post in posts:
        assert any(
            f"post_id={post.id}" in event
            and f"post_type={post.post_type}" in event
            and f"slug={post.slug}" in event
            and "failed_step=organ" in event
            and "Unknown organ" in event
            for event in failed_events
        )
    assert _event_messages(caplog, "protocol_processed") == [
        f"event=protocol_processed protocol_id={protocol.id} "
        "plan_status=ready ready=0 failed=3 draft=0 processed=True"
    ]


async def test_missing_summary_anchor_fails_only_the_summary(
    postgres_session, tmp_path, caplog
):
    plan = _plan(summary_anchors=["Dieser Satz steht nicht im Protokoll"])
    caplog.set_level(logging.INFO, logger="app.services.post_pipeline")
    protocol, result, _ = await _run(postgres_session, tmp_path, plan=plan)

    summary, haushalt, radweg = await _posts(postgres_session, protocol)

    assert summary.status == "failed"
    assert summary.failed_step == "source_retrieval"
    assert "Quellenanker" in summary.error
    assert len(summary.content_json["briefs"]) == 2
    assert summary.content_json["excerpts"] == []
    assert haushalt.status == "ready"
    assert haushalt.content_json["draft"]["sections"]
    assert radweg.status == "ready"
    assert radweg.content_json["draft"]["sections"]
    assert [post.status for post in result.posts] == ["failed", "ready", "ready"]

    failed_events = _event_messages(caplog, "post_failed")
    assert len(failed_events) == 1
    assert failed_events[0].startswith(
        f"event=post_failed protocol_id={protocol.id} post_id={summary.id} "
        "post_type=summary slug=summary failed_step=source_retrieval error="
    )
    assert "Quellenanker" in failed_events[0]
    assert _event_messages(caplog, "protocol_processed") == [
        f"event=protocol_processed protocol_id={protocol.id} "
        "plan_status=ready ready=2 failed=1 draft=0 processed=True"
    ]


async def test_missing_topic_anchor_fails_only_that_topic(postgres_session, tmp_path):
    plan = _plan(
        topic_briefs=[
            TopicBrief(
                slug="haushalt",
                title="Haushalt beschlossen",
                focus="Die wichtigsten Posten",
                relevance="Relevanz für alle Ortsteile.",
                source_anchors=["Dieser Satz steht nicht im Protokoll"],
            ),
            TopicBrief(
                slug="radweg",
                title="Radweg kommt im Sommer",
                focus="Der neue Weg",
                relevance="Bessere Verbindung.",
                source_anchors=[SUMMARY_ANCHOR_2],
            ),
        ]
    )
    protocol, result, _ = await _run(postgres_session, tmp_path, plan=plan)

    summary, haushalt, radweg = await _posts(postgres_session, protocol)

    assert summary.status == "ready"
    assert haushalt.status == "failed"
    assert haushalt.failed_step == "source_retrieval"
    assert radweg.status == "ready"
    assert radweg.content_json["draft"]["sections"]
    assert radweg.content_json["excerpts"][0]["anchor"] == SUMMARY_ANCHOR_2
    assert [post.status for post in result.posts] == ["ready", "failed", "ready"]


async def test_planner_schema_failure_marks_the_plan_failed_without_posts(
    postgres_session, tmp_path
):
    fake = FakeLLMClient(
        json_responses={"planner": [LLMSchemaError("planner returned bad JSON")]}
    )
    protocol = await _add_protocol(postgres_session)
    pipeline = PostPipeline(fake, output_dir=tmp_path)

    result = await pipeline.run(protocol, postgres_session)

    plan_row = await _plan_row(postgres_session, protocol)
    assert plan_row.status == "failed"
    assert plan_row.failed_step == "planner"
    assert "planner returned bad JSON" in plan_row.error
    assert await _posts(postgres_session, protocol) == []
    assert result.plan_status == "failed"
    assert result.posts == []
    assert protocol.processed is False


async def test_planner_failure_counts_posts_from_an_invalid_previous_plan(
    postgres_session, tmp_path, caplog
):
    protocol = await _add_protocol(postgres_session)
    postgres_session.add(
        EditorialPlanRow(
            protocol_id=protocol.id,
            status="ready",
            plan_json={"invalid": True},
        )
    )
    postgres_session.add_all(
        [
            Post(
                protocol_id=protocol.id,
                post_type="summary",
                slug="summary",
                post_index=0,
                title="Alter Summary-Titel",
                status="ready",
            ),
            Post(
                protocol_id=protocol.id,
                post_type="topic",
                slug="haushalt",
                post_index=1,
                title="Alter Themen-Titel",
                status="failed",
                failed_step="writer",
                error="alter Fehler",
            ),
        ]
    )
    await postgres_session.commit()

    fake = FakeLLMClient(
        json_responses={"planner": [LLMSchemaError("planner broke")]}
    )
    caplog.set_level(logging.INFO, logger="app.services.post_pipeline")

    result = await PostPipeline(fake, output_dir=tmp_path).run(
        protocol, postgres_session
    )

    assert result.plan_status == "failed"
    assert [post.status for post in result.posts] == ["ready", "failed"]
    assert _event_messages(caplog, "post_ready") == []
    assert _event_messages(caplog, "post_failed") == []
    assert _event_messages(caplog, "protocol_processed") == [
        f"event=protocol_processed protocol_id={protocol.id} "
        "plan_status=failed ready=1 failed=1 draft=0 processed=False"
    ]


async def test_planner_auth_failure_propagates_immediately(postgres_session, tmp_path):
    fake = FakeLLMClient(
        json_responses={"planner": [LLMAuthenticationError("Insufficient credits")]}
    )
    protocol = await _add_protocol(postgres_session)
    pipeline = PostPipeline(fake, output_dir=tmp_path)

    with pytest.raises(LLMAuthenticationError, match="Insufficient credits"):
        await pipeline.run(protocol, postgres_session)

    assert len(fake.calls) == 1


async def test_summary_writer_failure_marks_only_the_summary_failed(
    postgres_session, tmp_path
):
    plan = _plan()
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [
                LLMSchemaError("first writer failure"),
                LLMSchemaError("second writer failure"),
            ],
        }
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    result = await PostPipeline(fake, output_dir=tmp_path).run(
        protocol, postgres_session
    )

    summary, haushalt, radweg = await _posts(postgres_session, protocol)

    assert summary.status == "failed"
    assert summary.failed_step == "writer"
    assert "second writer failure" in summary.error
    assert haushalt.status == "ready"
    assert haushalt.content_json["draft"]["sections"]
    assert radweg.status == "ready"
    assert radweg.content_json["draft"]["sections"]
    assert [post.status for post in result.posts] == ["failed", "ready", "ready"]

    plan_row = await _plan_row(postgres_session, protocol)
    assert plan_row.status == "ready"
    assert protocol.processed is True
    assert [call.role for call in fake.calls] == [
        "planner",
        "summary_writer",
        "summary_writer",
        "topic_writer",
        "topic_fact_check",
        "caption_writer",
        "topic_kicker_choice",
        "topic_kicker_choice",
        "topic_visual_prompts",
        "topic_cover",
        "topic_cover_artifact_check",
        "topic_pair_art",
        "topic_pair_art_artifact_check",
        "topic_pair_art",
        "topic_pair_art_artifact_check",
        "topic_writer",
        "topic_fact_check",
        "caption_writer",
        "topic_kicker_choice",
        "topic_kicker_choice",
        "topic_visual_prompts",
        "topic_cover",
        "topic_cover_artifact_check",
        "topic_pair_art",
        "topic_pair_art_artifact_check",
        "topic_pair_art",
        "topic_pair_art_artifact_check",
    ]


async def test_red_summary_after_two_repairs_stays_ready_with_warning(
    postgres_session, tmp_path
):
    plan = _plan()
    original = _summary_draft(plan)
    first_repair = _summary_draft(plan)
    first_repair.points[0].body = (
        "Der erste korrigierte Beschluss ist belegt. " * 4
    )[:120].ljust(120, "x")
    latest_repair = _summary_draft(plan)
    latest_repair.points[0].body = (
        "Der zweite korrigierte Beschluss ist belegt. " * 4
    )[:120].ljust(120, "x")
    issues = [
        "Zitat: Die Zahl 12 | Befund: nicht im Protokoll | "
        "Korrektur: Zahl streichen"
    ]
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [original],
            "summary_fact_check": [
                FactCheckResult(issues=[issues[0]]),
                FactCheckResult(issues=[issues[0]]),
                FactCheckResult(issues=issues),
            ],
            "summary_repair": [first_repair, latest_repair],
            "caption_writer": [CaptionDraft(body="Der Rat hat entschieden.")],
            "summary_visual_prompts": [
                VisualPrompts(cover_prompt="Weite, ruhige Szene am Ortsrand.")
            ],
        },
        image_responses={"summary_cover": [_cover_png_bytes()]},
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    result = await PostPipeline(fake, output_dir=tmp_path).run(
        protocol, postgres_session
    )

    summary, haushalt, radweg = await _posts(postgres_session, protocol)

    assert summary.status == "ready"
    assert summary.failed_step is None
    assert summary.error is None
    assert summary.content_json["draft"]["points"][0]["body"] == (
        latest_repair.points[0].body
    )
    assert summary.fact_check_json == {
        "passed": False,
        "checked": True,
        "issues": issues,
        "repaired": True,
        "repair_attempts": 2,
    }
    assert summary.caption.startswith(f"{CAPTION_FIRST_LINE}\n")
    assert summary.content_markdown.startswith(f"# {latest_repair.cover_title}")
    slides = await _slides(postgres_session, summary)
    assert slides[1].body == latest_repair.points[0].body
    assets = await _assets(postgres_session, summary)
    assert len(assets) == 1
    assert assets[0].status == "ready"
    assert assets[0].path is not None
    assert haushalt.status == "ready"
    assert radweg.status == "ready"
    assert [post.status for post in result.posts] == ["ready", "ready", "ready"]
    assert [call.role for call in fake.calls[:8]] == [
        "planner",
        "summary_writer",
        "summary_fact_check",
        "summary_repair",
        "summary_fact_check",
        "summary_repair",
        "summary_fact_check",
        "caption_writer",
    ]
    assert len(fake.calls_for("summary_fact_check")) == 3
    assert len(fake.calls_for("summary_repair")) == 2
    assert issues[0] in fake.calls[3].prompt
    assert first_repair.points[0].body in fake.calls[5].prompt
    assert latest_repair.points[0].body in fake.calls[6].prompt


async def test_red_final_check_logs_a_contextual_warning(
    postgres_session, tmp_path, caplog
):
    plan = _plan()
    original = _summary_draft(plan)
    first_repair = _summary_draft(plan)
    first_repair.points[0].body = (
        "Der erste korrigierte Beschluss ist belegt. " * 4
    )[:120].ljust(120, "x")
    latest_repair = _summary_draft(plan)
    latest_repair.points[0].body = (
        "Der zweite korrigierte Beschluss ist belegt. " * 4
    )[:120].ljust(120, "x")
    first_issue = "Zitat: Erster Entwurf | Befund: nicht belegt | Korrektur: streichen"
    second_issue = "Zitat: Erste Korrektur | Befund: nicht belegt | Korrektur: streichen"
    final_issue = "Zitat: Zweite Korrektur | Befund: weiterhin nicht belegt | Korrektur: streichen"
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [original],
            "summary_fact_check": [
                FactCheckResult(issues=[first_issue]),
                FactCheckResult(issues=[second_issue]),
                FactCheckResult(issues=[final_issue]),
            ],
            "summary_repair": [first_repair, latest_repair],
            "caption_writer": [CaptionDraft(body="Der Rat hat entschieden.")],
            "summary_visual_prompts": [
                VisualPrompts(cover_prompt="Weite, ruhige Szene am Ortsrand.")
            ],
        },
        image_responses={"summary_cover": [_cover_png_bytes()]},
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    caplog.set_level(logging.WARNING, logger="app.services.post_pipeline")

    await PostPipeline(fake, output_dir=tmp_path).run(
        protocol, postgres_session
    )

    summary = (await _posts(postgres_session, protocol))[0]
    assert summary.status == "ready", (summary.failed_step, summary.error)
    assert summary.fact_check_json["passed"] is False
    assert summary.fact_check_json["checked"] is True
    assert summary.fact_check_json["repair_attempts"] == 2
    assert summary.content_json["draft"]["points"][0]["body"] == (
        latest_repair.points[0].body
    )

    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "app.services.post_pipeline"
        and record.levelno == logging.WARNING
    ]
    assert any(
        f"post {summary.id}" in message
        and "summary" in message
        and "passed=False" in message
        and "checked=True" in message
        and "repair_attempts=2" in message
        and final_issue in message
        for message in messages
    )


async def test_retry_of_warning_after_later_visual_failure_rechecks_first(
    postgres_session, tmp_path
):
    plan = _plan()
    draft = _summary_draft(plan)
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [draft],
            "summary_fact_check": [
                LLMSchemaError("first check returned bad JSON")
            ],
            "caption_writer": [CaptionDraft(body="Alte Caption")],
            "summary_visual_prompts": [
                VisualPrompts(cover_prompt="Alte ruhige Szene.")
            ],
        },
        image_responses={"summary_cover": [_cover_png_bytes()]},
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    pipeline = PostPipeline(fake, output_dir=tmp_path)
    await pipeline.run(protocol, postgres_session)

    summary = (await _posts(postgres_session, protocol))[0]
    assert summary.status == "ready"
    assert summary.fact_check_json["passed"] is False
    assert summary.fact_check_json["checked"] is False
    cached_draft = summary.content_json["draft"]

    summary.status = "failed"
    summary.failed_step = "render"
    summary.error = "render broke after the warning"
    for asset in await _assets(postgres_session, summary):
        asset.status = "pending"
        asset.path = None
        asset.error = None
    await postgres_session.commit()

    fake.script_json("summary_fact_check", FactCheckResult(issues=[]))
    fake.script_json("caption_writer", CaptionDraft(body="Neue Caption"))
    fake.script_json(
        "summary_visual_prompts",
        VisualPrompts(cover_prompt="Neue ruhige Szene."),
    )
    fake.script_image("summary_cover", _cover_png_bytes())
    start = len(fake.calls)

    result = await pipeline.retry_post(summary, postgres_session)

    retry_roles = [call.role for call in fake.calls[start:]]
    assert retry_roles[0] == "summary_fact_check"
    assert "summary_writer" not in retry_roles
    assert retry_roles.index("summary_fact_check") < retry_roles.index(
        "caption_writer"
    )
    assert retry_roles.index("summary_fact_check") < retry_roles.index(
        "summary_visual_prompts"
    )

    refreshed = (await _posts(postgres_session, protocol))[0]
    assert result.status == "ready"
    assert refreshed.status == "ready"
    assert refreshed.failed_step is None
    assert refreshed.error is None
    assert refreshed.content_json["draft"] == cached_draft
    assert refreshed.fact_check_json == {
        "passed": True,
        "checked": True,
        "issues": [],
        "repaired": False,
        "repair_attempts": 0,
    }

    async def override_get_db():
        yield postgres_session

    app.dependency_overrides[get_db] = override_get_db
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            list_response = await client.get(
                f"/api/protocols/{protocol.id}/posts"
            )
    finally:
        app.dependency_overrides.clear()

    assert list_response.status_code == 200
    listed = next(
        post for post in list_response.json() if post["id"] == summary.id
    )
    assert listed["review_required"] is False


async def test_second_repair_failure_keeps_the_first_repaired_draft(
    postgres_session, tmp_path
):
    plan = _plan()
    original = _summary_draft(plan)
    first_repair = _summary_draft(plan)
    first_repair.points[0].body = (
        "Der erste korrigierte Beschluss ist belegt. " * 4
    )[:120].ljust(120, "x")
    first_issue = "Zitat: Erster Entwurf | Befund: nicht belegt | Korrektur: streichen"
    second_issue = "Zitat: Erste Korrektur | Befund: nicht belegt | Korrektur: streichen"
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [original],
            "summary_fact_check": [
                FactCheckResult(issues=[first_issue]),
                FactCheckResult(issues=[second_issue]),
            ],
            "summary_repair": [
                first_repair,
                LLMSchemaError("second repair failed"),
            ],
            "caption_writer": [CaptionDraft(body="Der Rat hat entschieden.")],
            "summary_visual_prompts": [
                VisualPrompts(cover_prompt="Weite, ruhige Szene am Ortsrand.")
            ],
        },
        image_responses={"summary_cover": [_cover_png_bytes()]},
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    await PostPipeline(fake, output_dir=tmp_path).run(
        protocol, postgres_session
    )

    summary, haushalt, radweg = await _posts(postgres_session, protocol)

    assert summary.status == "ready"
    assert summary.failed_step is None
    assert summary.error is None
    assert summary.content_json["draft"]["points"][0]["body"] == (
        first_repair.points[0].body
    )
    assert summary.fact_check_json == {
        "passed": False,
        "checked": True,
        "issues": [
            second_issue,
            "Technischer Fehler bei der Korrektur: second repair failed",
        ],
        "repaired": True,
        "repair_attempts": 2,
    }
    assert summary.caption.startswith(f"{CAPTION_FIRST_LINE}\n")
    slides = await _slides(postgres_session, summary)
    assert slides[1].body == first_repair.points[0].body.strip()
    assets = await _assets(postgres_session, summary)
    assert len(assets) == 1
    assert assets[0].status == "ready"
    assert assets[0].path is not None
    assert haushalt.status == "ready"
    assert radweg.status == "ready"
    assert [call.role for call in fake.calls[:8]] == [
        "planner",
        "summary_writer",
        "summary_fact_check",
        "summary_repair",
        "summary_fact_check",
        "summary_repair",
        "caption_writer",
        "summary_visual_prompts",
    ]
    assert second_issue in fake.calls[5].prompt


async def test_repair_technical_failure_stays_ready_with_warning(
    postgres_session, tmp_path
):
    plan = _plan()
    draft = _summary_draft(plan)
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [draft],
            "summary_fact_check": [FactCheckResult(issues=["Ein Problem"])],
            "summary_repair": [LLMSchemaError("repair returned bad JSON")],
            "caption_writer": [
                CaptionDraft(body="Der Rat hat wichtige Entscheidungen getroffen.")
            ],
            "summary_visual_prompts": [
                VisualPrompts(cover_prompt="Weite, ruhige Szene am Ortsrand.")
            ],
        },
        image_responses={"summary_cover": [_cover_png_bytes()]},
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    await PostPipeline(fake, output_dir=tmp_path).run(protocol, postgres_session)

    summary, haushalt, radweg = await _posts(postgres_session, protocol)

    assert summary.status == "ready"
    assert summary.failed_step is None
    assert summary.error is None
    assert summary.content_json["draft"]["points"][0]["body"] == (
        draft.points[0].body
    )
    assert summary.fact_check_json == {
        "passed": False,
        "checked": True,
        "issues": [
            "Ein Problem",
            "Technischer Fehler bei der Korrektur: repair returned bad JSON",
        ],
        "repaired": False,
        "repair_attempts": 1,
    }
    assert summary.caption.startswith(f"{CAPTION_FIRST_LINE}\n")
    assert await _slides(postgres_session, summary)
    assets = await _assets(postgres_session, summary)
    assert len(assets) == 1
    assert assets[0].status == "ready"
    assert assets[0].path is not None
    assert haushalt.status == "ready"
    assert radweg.status == "ready"
    assert [call.role for call in fake.calls[:5]] == [
        "planner",
        "summary_writer",
        "summary_fact_check",
        "summary_repair",
        "caption_writer",
    ]


async def test_first_check_technical_failure_stays_ready_with_original_draft(
    postgres_session, tmp_path, caplog
):
    plan = _plan()
    draft = _summary_draft(plan)
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [draft],
            "summary_fact_check": [
                LLMSchemaError("first check returned bad JSON")
            ],
            "caption_writer": [
                CaptionDraft(body="Der Rat hat wichtige Entscheidungen getroffen.")
            ],
            "summary_visual_prompts": [
                VisualPrompts(cover_prompt="Weite, ruhige Szene am Ortsrand.")
            ],
        },
        image_responses={"summary_cover": [_cover_png_bytes()]},
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    caplog.set_level(logging.WARNING, logger="app.services.post_pipeline")
    await PostPipeline(fake, output_dir=tmp_path).run(protocol, postgres_session)

    summary, haushalt, radweg = await _posts(postgres_session, protocol)

    assert summary.status == "ready"
    assert summary.failed_step is None
    assert summary.error is None
    assert summary.content_json["draft"]["points"][0]["body"] == (
        draft.points[0].body
    )
    assert summary.fact_check_json == {
        "passed": False,
        "checked": False,
        "issues": [
            "Technischer Fehler bei der Faktenprüfung: "
            "first check returned bad JSON"
        ],
        "repaired": False,
        "repair_attempts": 0,
    }
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "app.services.post_pipeline"
        and record.levelno == logging.WARNING
    ]
    assert any(
        f"post {summary.id}" in message
        and "summary" in message
        and "passed=False" in message
        and "checked=False" in message
        and "repair_attempts=0" in message
        and "Technischer Fehler bei der Faktenprüfung" in message
        for message in messages
    )
    assert summary.caption.startswith(f"{CAPTION_FIRST_LINE}\n")
    assert summary.content_markdown.startswith(f"# {draft.cover_title}")
    assert await _slides(postgres_session, summary)
    assets = await _assets(postgres_session, summary)
    assert len(assets) == 1
    assert assets[0].status == "ready"
    assert assets[0].path is not None
    assert haushalt.status == "ready"
    assert radweg.status == "ready"
    assert len(fake.calls_for("summary_fact_check")) == 1
    assert fake.calls_for("summary_repair") == []
    assert [call.role for call in fake.calls[:4]] == [
        "planner",
        "summary_writer",
        "summary_fact_check",
        "caption_writer",
    ]


async def test_final_check_technical_failure_keeps_the_repaired_draft(
    postgres_session, tmp_path
):
    plan = _plan()
    draft = _summary_draft(plan)
    repaired = _summary_draft(plan)
    repaired.points[0].body = (
        "Der korrigierte Beschluss ist belegt. " * 5
    )[:120].ljust(120, "x")
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [draft],
            "summary_fact_check": [
                FactCheckResult(issues=["Ein Problem"]),
                LLMSchemaError("final check failed"),
            ],
            "summary_repair": [repaired],
            "caption_writer": [
                CaptionDraft(body="Der Rat hat wichtige Entscheidungen getroffen.")
            ],
            "summary_visual_prompts": [
                VisualPrompts(cover_prompt="Weite, ruhige Szene am Ortsrand.")
            ],
        },
        image_responses={"summary_cover": [_cover_png_bytes()]},
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    await PostPipeline(fake, output_dir=tmp_path).run(protocol, postgres_session)

    summary, haushalt, radweg = await _posts(postgres_session, protocol)

    assert summary.status == "ready"
    assert summary.failed_step is None
    assert summary.content_json["draft"]["points"][0]["body"] == (
        repaired.points[0].body
    )
    assert summary.fact_check_json == {
        "passed": False,
        "checked": False,
        "issues": [
            "Technischer Fehler bei der Faktenprüfung: final check failed"
        ],
        "repaired": True,
        "repair_attempts": 1,
    }
    assert summary.caption.startswith(f"{CAPTION_FIRST_LINE}\n")
    summary_slides = await _slides(postgres_session, summary)
    assert summary_slides[1].body == repaired.points[0].body
    assert haushalt.status == "ready"
    assert radweg.status == "ready"
    assert [call.role for call in fake.calls[:6]] == [
        "planner",
        "summary_writer",
        "summary_fact_check",
        "summary_repair",
        "summary_fact_check",
        "caption_writer",
    ]


async def test_summary_fact_check_authentication_failure_propagates(
    postgres_session, tmp_path
):
    plan = _plan()
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [_summary_draft(plan)],
            "summary_fact_check": [
                LLMAuthenticationError("Insufficient credits")
            ],
        }
    )
    protocol = await _add_protocol(postgres_session)

    with pytest.raises(LLMAuthenticationError, match="Insufficient credits"):
        await PostPipeline(fake, output_dir=tmp_path).run(
            protocol, postgres_session
        )

    assert len(fake.calls_for("summary_fact_check")) == 1


async def test_unexpected_fact_check_error_fails_the_post_at_fact_check(
    postgres_session, tmp_path
):
    plan = _plan()
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [_summary_draft(plan)],
            "summary_fact_check": [RuntimeError("fact check broke")],
        }
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    await PostPipeline(fake, output_dir=tmp_path).run(protocol, postgres_session)

    summary, haushalt, radweg = await _posts(postgres_session, protocol)

    assert summary.status == "failed"
    assert summary.failed_step == "fact_check"
    assert "fact check broke" in summary.error
    assert haushalt.status == "ready"
    assert radweg.status == "ready"


async def test_caption_failure_records_the_caption_step(postgres_session, tmp_path):
    plan = _plan()
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [_summary_draft(plan)],
            "summary_fact_check": [FactCheckResult(issues=[])],
            "caption_writer": [LLMSchemaError("caption returned bad JSON")],
        }
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    await PostPipeline(fake, output_dir=tmp_path).run(protocol, postgres_session)

    summary, haushalt, radweg = await _posts(postgres_session, protocol)

    assert summary.status == "failed"
    assert summary.failed_step == "caption"
    assert "caption returned bad JSON" in summary.error
    assert summary.content_json["draft"]["cover_title"] == plan.summary_title
    assert haushalt.status == "ready"
    assert haushalt.content_json["draft"]["sections"]
    assert radweg.status == "ready"
    assert radweg.content_json["draft"]["sections"]


async def test_unfittable_summary_layout_records_the_slide_composer_step(
    postgres_session, tmp_path
):
    plan = _plan()
    draft = _summary_draft(plan)
    draft.cover_title = "Haushalt"
    draft.points[0].heading = (
        "Donaudampfschifffahrtsgesellschaft "
        "Donaudampfschifffahrtsgesellschaft "
        "Donaudampfschifffahrtsgesellschaft "
        "Donaudampfschifffahrtsgesellschaft "
        "Donaudampfschifffahrtsgesellschaft"
    )
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [draft],
            "summary_fact_check": [FactCheckResult(issues=[])],
            "caption_writer": [CaptionDraft(body="Caption")],
        }
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    await PostPipeline(fake, output_dir=tmp_path).run(protocol, postgres_session)

    summary, haushalt, radweg = await _posts(postgres_session, protocol)

    assert summary.status == "failed"
    assert summary.failed_step == "slide_composer"
    assert summary.title == "Haushalt"
    assert "heading" in summary.error
    assert [call.role for call in fake.calls[:2]] == [
        "planner",
        "summary_writer",
    ]
    assert haushalt.status == "ready"
    assert radweg.status == "ready"


async def test_rerun_resumes_draft_summary_and_topics_without_rewriting_content(
    postgres_session, tmp_path
):
    plan = _plan()
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [_summary_draft(plan)],
            "summary_fact_check": [FactCheckResult(issues=[])],
            "caption_writer": [CaptionDraft(body="Der Rat hat entschieden.")],
        }
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    await PostPipeline(fake, output_dir=tmp_path).run(protocol, postgres_session)

    summary, haushalt, radweg = await _posts(postgres_session, protocol)
    assert summary.status == "failed"
    assert summary.failed_step == "visual_prompts"
    assert len(await _slides(postgres_session, summary)) == 3
    assert len(fake.calls_for("summary_writer")) == 1
    assert len(fake.calls_for("topic_writer")) == 2

    # A Beitrag that was already ready before the caption-prefix change keeps
    # its legacy caption; the rerun must not rewrite existing ready posts.
    legacy_caption = (
        "Illustration: KI-generiert.\n\n"
        "Gemeinderat Rosdorf · Sitzung vom 15.01.2024\n"
    )
    haushalt.caption = legacy_caption

    # Simulate a job that saved the content but stopped before the terminal
    # transition, so the next run resumes at the visual stage.
    summary.status = "draft"
    summary.failed_step = None
    summary.error = None
    await postgres_session.commit()

    fake.script_json(
        "summary_visual_prompts",
        VisualPrompts(cover_prompt="Weite, ruhige Szene am Ortsrand."),
    )
    fake.script_image("summary_cover", _cover_png_bytes())
    _script_topics_success(fake, plan=plan)
    second_result = await PostPipeline(fake, output_dir=tmp_path).run(
        protocol, postgres_session
    )

    summary, haushalt_again, radweg_again = await _posts(
        postgres_session, protocol
    )
    assert summary.status == "ready"
    assert len(await _slides(postgres_session, summary)) == 3
    assert len(fake.calls_for("summary_writer")) == 1
    assert len(fake.calls_for("summary_visual_prompts")) == 2
    assert len(fake.image_calls) == 7
    assert len(fake.calls_for("topic_writer")) == 2
    assert haushalt.status == haushalt_again.status == "ready"
    assert radweg.status == radweg_again.status == "ready"
    assert haushalt_again.caption == legacy_caption
    assert haushalt.content_json["draft"]["sections"]
    assert [post.status for post in second_result.posts] == [
        "ready",
        "ready",
        "ready",
    ]


async def test_rerun_never_retries_a_failed_summary(postgres_session, tmp_path):
    plan = _plan()
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [
                LLMSchemaError("first writer failure"),
                LLMSchemaError("second writer failure"),
            ],
        }
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    pipeline = PostPipeline(fake, output_dir=tmp_path)
    await pipeline.run(protocol, postgres_session)

    summary, _, _ = await _posts(postgres_session, protocol)
    assert summary.status == "failed"
    assert len(fake.calls_for("summary_writer")) == 2
    assert len(fake.calls_for("topic_writer")) == 2

    _script_summary_success(fake, plan=plan)
    _script_topics_success(fake, plan=plan)
    await pipeline.run(protocol, postgres_session)

    summary, haushalt, radweg = await _posts(postgres_session, protocol)
    assert summary.status == "failed"
    assert len(fake.calls_for("summary_writer")) == 2
    assert len(fake.calls_for("topic_writer")) == 2
    assert haushalt.status == "ready"
    assert haushalt.content_json["draft"]["sections"]
    assert radweg.status == "ready"


async def test_successful_repair_recomposes_the_summary_from_the_repaired_draft(
    postgres_session, tmp_path
):
    plan = _plan()
    original = _summary_draft(plan)
    repaired = _summary_draft(plan)
    repaired.points[0].body = ("Der korrigierte Beschluss ist belegt. " * 5)[
        :120
    ].ljust(120, "x")
    issues = ["Der erste Entwurf enthielt eine unbelegte Zahl."]
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [original],
            "summary_fact_check": [
                FactCheckResult(issues=issues),
                FactCheckResult(issues=[]),
            ],
            "summary_repair": [repaired],
            "caption_writer": [CaptionDraft(body="Der Rat hat entschieden.")],
            "summary_visual_prompts": [
                VisualPrompts(cover_prompt="Weite, ruhige Szene am Ortsrand.")
            ],
        },
        image_responses={"summary_cover": [_cover_png_bytes()]},
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    await PostPipeline(fake, output_dir=tmp_path).run(protocol, postgres_session)

    summary, _, _ = await _posts(postgres_session, protocol)
    slides = await _slides(postgres_session, summary)

    assert summary.status == "ready"
    assert summary.content_json["draft"]["points"][0]["body"] == (
        repaired.points[0].body
    )
    assert slides[1].body == repaired.points[0].body
    assert summary.fact_check_json == {
        "passed": True,
        "checked": True,
        "issues": [],
        "repaired": True,
        "repair_attempts": 1,
    }


async def test_two_successful_repairs_then_pass_records_two_attempts(
    postgres_session, tmp_path
):
    plan = _plan()
    original = _summary_draft(plan)
    first_repair = _summary_draft(plan)
    first_repair.points[0].body = (
        "Der erste korrigierte Beschluss ist belegt. " * 4
    )[:120].ljust(120, "x")
    latest_repair = _summary_draft(plan)
    latest_repair.points[0].body = (
        "Der zweite korrigierte Beschluss ist belegt. " * 4
    )[:120].ljust(120, "x")
    fake = FakeLLMClient(
        json_responses={
            "planner": [plan],
            "summary_writer": [original],
            "summary_fact_check": [
                FactCheckResult(issues=["Erster Befund"]),
                FactCheckResult(issues=["Zweiter Befund"]),
                FactCheckResult(issues=[]),
            ],
            "summary_repair": [first_repair, latest_repair],
            "caption_writer": [CaptionDraft(body="Der Rat hat entschieden.")],
            "summary_visual_prompts": [
                VisualPrompts(cover_prompt="Weite, ruhige Szene am Ortsrand.")
            ],
        },
        image_responses={"summary_cover": [_cover_png_bytes()]},
    )
    _script_topics_success(fake, plan=plan)
    protocol = await _add_protocol(postgres_session)
    await PostPipeline(fake, output_dir=tmp_path).run(protocol, postgres_session)

    summary, _, _ = await _posts(postgres_session, protocol)
    slides = await _slides(postgres_session, summary)

    assert summary.status == "ready"
    assert summary.content_json["draft"]["points"][0]["body"] == (
        latest_repair.points[0].body
    )
    assert slides[1].body == latest_repair.points[0].body
    assert summary.fact_check_json == {
        "passed": True,
        "checked": True,
        "issues": [],
        "repaired": True,
        "repair_attempts": 2,
    }
    assert len(fake.calls_for("summary_fact_check")) == 3
    assert len(fake.calls_for("summary_repair")) == 2
