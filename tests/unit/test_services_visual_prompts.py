"""Behaviour tests for the stateless summary visual-prompt role."""

import pytest

from app.core.image_prompt_style import POSITIVE_SINGLE_SCENE_DESCRIPTION
from app.core.post_models import (
    SummaryDraft,
    TopicDraft,
    TopicVisualPrompts,
    VisualPrompts,
)
from app.services.llm_client import LLMAuthenticationError, LLMSchemaError
from app.services.visual_prompts import (
    SUMMARY_VISUAL_PROMPTS_ROLE,
    TOPIC_VISUAL_PROMPTS_ROLE,
    VisualPromptError,
    write_summary_visual_prompts,
    write_topic_visual_prompts,
)
from tests.support.fake_llm import FakeLLMClient

PROTOCOL_TEXT = "TOP 5 Haushalt\nDer Rat beschließt den Haushalt einstimmig.\n"


def _draft() -> SummaryDraft:
    return SummaryDraft(
        cover_title="Was der Rat in Rosdorf entschieden hat",
        points=[
            {
                "kicker": "Haushalt",
                "heading": "Der Rat hat den Haushalt beschlossen",
                "body": "x" * 120,
            },
            {
                "kicker": "Radweg",
                "heading": "Der Radweg kommt im Sommer",
                "body": "y" * 120,
            },
        ],
    )


async def test_visual_prompt_writer_gets_only_the_summary_draft():
    fake = FakeLLMClient(
        json_responses={
            SUMMARY_VISUAL_PROMPTS_ROLE: [
                VisualPrompts(cover_prompt="Weite, ruhige Szene am Ortsrand.")
            ]
        }
    )

    result = await write_summary_visual_prompts(_draft(), fake)

    assert result.cover_prompt == "Weite, ruhige Szene am Ortsrand."
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call.role == "summary_visual_prompts"
    assert call.schema is VisualPrompts
    assert _draft().cover_title in call.prompt
    assert _draft().points[0].heading in call.prompt
    assert "Photorealistic editorial and reportage photography" in call.prompt
    assert "No frame" in call.prompt
    assert POSITIVE_SINGLE_SCENE_DESCRIPTION in call.prompt
    assert "picture-in-picture" not in call.prompt
    assert "collage" not in call.prompt
    assert "split screen" not in call.prompt
    assert "atmosphärische Illustration" not in call.prompt
    assert PROTOCOL_TEXT not in call.prompt
    assert "Themenbrief" not in call.prompt


async def test_visual_prompt_writer_raises_a_clear_error_on_schema_failure():
    fake = FakeLLMClient(
        json_responses={
            SUMMARY_VISUAL_PROMPTS_ROLE: [LLMSchemaError("bad visual JSON")]
        }
    )

    with pytest.raises(VisualPromptError, match="visual"):
        await write_summary_visual_prompts(_draft(), fake)


async def test_visual_prompt_writer_leaves_authentication_errors_to_the_pipeline():
    fake = FakeLLMClient(
        json_responses={
            SUMMARY_VISUAL_PROMPTS_ROLE: [
                LLMAuthenticationError("Insufficient credits")
            ]
        }
    )

    with pytest.raises(LLMAuthenticationError, match="Insufficient credits"):
        await write_summary_visual_prompts(_draft(), fake)


def _topic_draft() -> TopicDraft:
    return TopicDraft(
        title="Was der Rat zum Haushalt in Rosdorf entschieden hat",
        sections=[
            {
                "h2": "Der Rat hat den Haushalt einstimmig beschlossen",
                "paragraphs": ["Der Rat hat den Haushalt beschlossen."],
            },
            {
                "h2": "Was jetzt mit den Mitteln für die Ortsteile passiert",
                "paragraphs": ["Die Verwaltung setzt die Mittel im Frühjahr um."],
            },
        ],
    )


async def test_topic_visual_prompt_writer_gets_only_its_draft_and_pair_count():
    fake = FakeLLMClient(
        json_responses={
            TOPIC_VISUAL_PROMPTS_ROLE: [
                TopicVisualPrompts(
                    cover_prompt="Weite, ruhige Szene am Ortsrand.",
                    artwork_prompts=["Paar eins", "Paar zwei"],
                )
            ]
        }
    )

    result = await write_topic_visual_prompts(_topic_draft(), 2, fake)

    assert result.cover_prompt == "Weite, ruhige Szene am Ortsrand."
    assert result.artwork_prompts == ["Paar eins", "Paar zwei"]
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call.role == "topic_visual_prompts"
    assert call.schema is TopicVisualPrompts
    assert _topic_draft().title in call.prompt
    assert _topic_draft().sections[0].h2 in call.prompt
    assert "exactly 2 separate prompts" in call.prompt
    assert "Return exactly 3 image prompts" in call.prompt
    assert "Photorealistic editorial and reportage photography" in call.prompt
    assert "No frame" in call.prompt
    assert POSITIVE_SINGLE_SCENE_DESCRIPTION in call.prompt
    for forbidden in (
        "seams",
        "panels",
        "splits",
        "halves",
        "diptychs",
        "triptychs",
        "left/right",
        "picture-in-picture",
        "collage",
        "split screen",
        "vertical divider",
    ):
        assert forbidden not in call.prompt
    assert "atmosphärische Illustration" not in call.prompt
    assert PROTOCOL_TEXT not in call.prompt
    assert "Summary" not in call.prompt
    assert "Themenbrief" not in call.prompt


async def test_topic_visual_prompt_writer_requests_a_dedicated_single_prompt():
    fake = FakeLLMClient(
        json_responses={
            TOPIC_VISUAL_PROMPTS_ROLE: [
                TopicVisualPrompts(
                    cover_prompt="Cover",
                    artwork_prompts=["Paar eins", "Paar zwei"],
                    single_prompt="Central 360 strip scene",
                )
            ]
        }
    )

    result = await write_topic_visual_prompts(
        _topic_draft(), 2, fake, has_single=True
    )

    assert result.single_prompt == "Central 360 strip scene"
    assert "single_prompt" in fake.calls[0].prompt
    assert "middle third" in fake.calls[0].prompt
    assert "outer areas may be cropped" in fake.calls[0].prompt
    assert POSITIVE_SINGLE_SCENE_DESCRIPTION in fake.calls[0].prompt
    assert "no visible centre panel" not in fake.calls[0].prompt


async def test_topic_visual_prompt_writer_retries_a_missing_single_prompt():
    fake = FakeLLMClient(
        json_responses={
            TOPIC_VISUAL_PROMPTS_ROLE: [
                TopicVisualPrompts(
                    cover_prompt="Cover",
                    artwork_prompts=["Paar eins", "Paar zwei"],
                ),
                TopicVisualPrompts(
                    cover_prompt="Neues Cover",
                    artwork_prompts=["Paar eins", "Paar zwei"],
                    single_prompt="Central 360 strip scene",
                ),
            ]
        }
    )

    result = await write_topic_visual_prompts(
        _topic_draft(), 2, fake, has_single=True
    )

    assert result.single_prompt == "Central 360 strip scene"
    assert len(fake.calls) == 2
    assert "single_prompt" in fake.calls[1].prompt
    assert "did not return a single_prompt" in fake.calls[1].prompt


async def test_topic_visual_prompt_writer_rejects_a_missing_single_prompt_after_retry():
    fake = FakeLLMClient(
        json_responses={
            TOPIC_VISUAL_PROMPTS_ROLE: [
                TopicVisualPrompts(
                    cover_prompt="Cover",
                    artwork_prompts=["Paar eins", "Paar zwei"],
                ),
                TopicVisualPrompts(
                    cover_prompt="Cover",
                    artwork_prompts=["Paar eins", "Paar zwei"],
                ),
            ]
        }
    )

    with pytest.raises(VisualPromptError, match="single_prompt"):
        await write_topic_visual_prompts(
            _topic_draft(), 2, fake, has_single=True
        )

    assert len(fake.calls) == 2


async def test_topic_visual_prompt_writer_retries_the_wrong_artwork_count():
    fake = FakeLLMClient(
        json_responses={
            TOPIC_VISUAL_PROMPTS_ROLE: [
                TopicVisualPrompts(
                    cover_prompt="Cover",
                    artwork_prompts=["Nur ein Paar"],
                ),
                TopicVisualPrompts(
                    cover_prompt="Neues Cover",
                    artwork_prompts=["Paar eins", "Paar zwei"],
                ),
            ]
        }
    )

    result = await write_topic_visual_prompts(_topic_draft(), 2, fake)

    assert result.cover_prompt == "Neues Cover"
    assert result.artwork_prompts == ["Paar eins", "Paar zwei"]
    assert len(fake.calls) == 2
    assert "Correction Note" not in fake.calls[0].prompt
    assert "Correction Note" in fake.calls[1].prompt
    assert "1 artwork prompts, expected 2" in fake.calls[1].prompt
    assert "exactly 3 image prompts" in fake.calls[1].prompt


async def test_topic_visual_prompt_writer_retries_a_schema_failure():
    fake = FakeLLMClient(
        json_responses={
            TOPIC_VISUAL_PROMPTS_ROLE: [
                LLMSchemaError("bad visual JSON"),
                TopicVisualPrompts(
                    cover_prompt="Neues Cover",
                    artwork_prompts=["Paar eins", "Paar zwei"],
                ),
            ]
        }
    )

    result = await write_topic_visual_prompts(_topic_draft(), 2, fake)

    assert result.artwork_prompts == ["Paar eins", "Paar zwei"]
    assert len(fake.calls) == 2
    assert "bad visual JSON" in fake.calls[1].prompt


async def test_topic_visual_prompt_writer_rejects_the_wrong_artwork_count_after_retry():
    fake = FakeLLMClient(
        json_responses={
            TOPIC_VISUAL_PROMPTS_ROLE: [
                TopicVisualPrompts(
                    cover_prompt="Cover", artwork_prompts=["Nur ein Paar"]
                ),
                TopicVisualPrompts(
                    cover_prompt="Cover", artwork_prompts=["Nur ein Paar"]
                ),
            ]
        }
    )

    with pytest.raises(VisualPromptError, match="expected 2"):
        await write_topic_visual_prompts(_topic_draft(), 2, fake)

    assert len(fake.calls) == 2


async def test_topic_visual_prompt_writer_retries_explicit_split_composition_language():
    fake = FakeLLMClient(
        json_responses={
            TOPIC_VISUAL_PROMPTS_ROLE: [
                TopicVisualPrompts(
                    cover_prompt="Cover",
                    artwork_prompts=[
                        "A room arranged as a diptych with a centre seam",
                        "A clean continuous scene",
                    ],
                ),
                TopicVisualPrompts(
                    cover_prompt="Cover",
                    artwork_prompts=[
                        "A continuous council chamber scene",
                        "A clean continuous scene",
                    ],
                ),
            ]
        }
    )

    result = await write_topic_visual_prompts(_topic_draft(), 2, fake)

    assert result.artwork_prompts == [
        "A continuous council chamber scene",
        "A clean continuous scene",
    ]
    assert len(fake.calls) == 2
    correction = fake.calls[1].prompt
    assert "described more than one scene" in correction
    assert "Every prompt must describe one single continuous scene" in correction
    assert POSITIVE_SINGLE_SCENE_DESCRIPTION in correction
    assert "diptych/triptych" in correction
    assert "centre seam" in correction
    assert "without seams, panels, halves or left/right portions" not in correction


async def test_topic_visual_prompt_writer_rejects_split_language_after_retry():
    broken = TopicVisualPrompts(
        cover_prompt="Cover",
        artwork_prompts=[
            "A diptych with a centre seam",
            "A clean continuous scene",
        ],
    )
    fake = FakeLLMClient(
        json_responses={
            TOPIC_VISUAL_PROMPTS_ROLE: [broken, broken],
        }
    )

    with pytest.raises(VisualPromptError, match="more than one scene"):
        await write_topic_visual_prompts(_topic_draft(), 2, fake)

    assert len(fake.calls) == 2


@pytest.mark.parametrize(
    "prompt",
    [
        "A diptych of two council scenes",
        "A triptych of the market square",
        "A split screen showing the budget debate",
        "A multi-panel composition of the town hall",
        "Two panels of the council chamber",
        "The left half shows the mayor speaking",
        "The right portion shows the audience",
        "The left third shows the entrance",
        "A vertical divider runs through the scene",
        "A vertical separator splits the frame",
        "A panel layout across the spread",
        "A panel split of the debate",
        "The left/right half of the room",
        "A collage of council moments",
        "A picture-in-picture inset of the budget chart",
        "An image pair composition of the market square",
        "A centre seam divides the room",
        "A center seam divides the room",
        "Three panels of the council chamber",
        "Multiple panels show the market",
    ],
)
async def test_topic_visual_prompt_writer_rejects_explicit_composition_terms(prompt):
    broken = TopicVisualPrompts(
        cover_prompt=prompt,
        artwork_prompts=[
            "A continuous council chamber scene",
            "A clean continuous scene",
        ],
    )
    fake = FakeLLMClient(
        json_responses={
            TOPIC_VISUAL_PROMPTS_ROLE: [broken, broken],
        }
    )

    with pytest.raises(VisualPromptError, match="more than one scene"):
        await write_topic_visual_prompts(_topic_draft(), 2, fake)

    assert len(fake.calls) == 2


async def test_topic_visual_prompt_writer_accepts_natural_scene_language():
    fake = FakeLLMClient(
        json_responses={
            TOPIC_VISUAL_PROMPTS_ROLE: [
                TopicVisualPrompts(
                    cover_prompt="The seam of her coat catches the light.",
                    artwork_prompts=[
                        "The council split over the budget, leaning in over "
                        "the papers.",
                        "A wooden panel on the wall and a crowd divided into "
                        "halves around the entrance.",
                    ],
                )
            ]
        }
    )

    result = await write_topic_visual_prompts(_topic_draft(), 2, fake)

    assert result.cover_prompt == "The seam of her coat catches the light."
    assert result.artwork_prompts[0].startswith("The council split over")
    assert len(fake.calls) == 1


async def test_topic_visual_prompt_writer_leaves_authentication_errors_to_the_pipeline():
    fake = FakeLLMClient(
        json_responses={
            TOPIC_VISUAL_PROMPTS_ROLE: [
                LLMAuthenticationError("Insufficient credits")
            ]
        }
    )

    with pytest.raises(LLMAuthenticationError, match="Insufficient credits"):
        await write_topic_visual_prompts(_topic_draft(), 2, fake)
