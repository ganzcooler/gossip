"""Behaviour tests for the shared fact-check and repair gate."""

import pytest

from app.core.post_models import (
    FactCheckResult,
    SourceExcerpt,
    SummaryBrief,
    SummaryDraft,
    TopicBrief,
)
from app.services.fact_checker import (
    enforce_fact_check,
    fact_check_json,
    fact_check_passed,
    review_required,
)
from app.services.llm_client import (
    LLMAuthenticationError,
    LLMSchemaError,
    LLMTransportError,
)
from tests.support.fake_llm import FakeLLMClient

PROTOCOL_TEXT = (
    "TOP 1 Begrüßung\n"
    "Der Vorsitzende eröffnet die Sitzung.\n"
    "\n"
    "TOP 5 Haushalt\n"
    "Der Rat beschließt den Haushalt einstimmig.\n"
)

EXCERPTS = [
    SourceExcerpt(
        anchor="Der Rat beschließt den Haushalt einstimmig.",
        excerpt="Der Rat beschließt den Haushalt einstimmig.",
    )
]

BRIEFS = [
    SummaryBrief(
        point="Der Haushalt wurde einstimmig beschlossen.",
        relevance="Die Mittel sind für alle Ortsteile wichtig.",
        source_anchors=["Der Rat beschließt den Haushalt einstimmig."],
    )
]

TOPIC_BRIEF = TopicBrief(
    slug="haushalt",
    title="Haushalt beschlossen",
    focus="Die wichtigsten Posten im Gemeindehaushalt",
    relevance="Die Entscheidung betrifft alle Ortsteile.",
    source_anchors=["Der Rat beschließt den Haushalt einstimmig."],
)


def _draft(body: str = "x" * 120) -> SummaryDraft:
    return SummaryDraft(
        cover_title="Was der Rat in Rosdorf entschieden hat",
        points=[
            {
                "kicker": "Haushalt",
                "heading": "Der Rat hat den Haushalt beschlossen",
                "body": body,
            },
            {
                "kicker": "Radweg",
                "heading": "Der Radweg kommt im Sommer",
                "body": "y" * 120,
            },
        ],
    )


async def _gate(draft, fake, **overrides):
    arguments = {
        "draft_schema": SummaryDraft,
        "briefs": BRIEFS,
        "protocol_text": PROTOCOL_TEXT,
        "fact_check_role": "summary_fact_check",
        "repair_role": "summary_repair",
    }
    arguments.update(overrides)
    return await enforce_fact_check(draft, EXCERPTS, fake, **arguments)


async def test_empty_issue_list_passes_without_a_repair_call():
    draft = _draft()
    fake = FakeLLMClient(
        json_responses={"summary_fact_check": [FactCheckResult(issues=[])]}
    )

    outcome = await _gate(draft, fake)

    assert outcome.draft == draft
    assert outcome.passed is True
    assert outcome.checked is True
    assert outcome.repaired is False
    assert outcome.repair_attempts == 0
    assert outcome.issues == ()
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call.role == "summary_fact_check"
    assert call.schema is FactCheckResult
    assert draft.cover_title in call.prompt
    assert EXCERPTS[0].excerpt in call.prompt
    assert BRIEFS[0].point in call.prompt
    assert PROTOCOL_TEXT in call.prompt


async def test_issues_trigger_one_repair_and_a_second_check():
    draft = _draft()
    repaired = _draft(body="z" * 120)
    issues = ["Die Zahl 12 ist in den Quellen nicht belegt."]
    fake = FakeLLMClient(
        json_responses={
            "summary_fact_check": [
                FactCheckResult(issues=issues),
                FactCheckResult(issues=[]),
            ],
            "summary_repair": [repaired],
        }
    )

    outcome = await _gate(draft, fake)

    assert outcome.draft == repaired
    assert outcome.passed is True
    assert outcome.checked is True
    assert outcome.repaired is True
    assert outcome.repair_attempts == 1
    assert outcome.issues == ()
    assert [call.role for call in fake.calls] == [
        "summary_fact_check",
        "summary_repair",
        "summary_fact_check",
    ]
    assert fake.calls[1].schema is SummaryDraft
    assert issues[0] in fake.calls[1].prompt
    assert EXCERPTS[0].excerpt in fake.calls[1].prompt
    assert BRIEFS[0].point in fake.calls[1].prompt
    assert PROTOCOL_TEXT in fake.calls[1].prompt
    assert repaired.cover_title in fake.calls[2].prompt
    assert BRIEFS[0].point in fake.calls[2].prompt
    assert PROTOCOL_TEXT in fake.calls[2].prompt


async def test_style_finding_uses_the_same_repair_and_recheck_loop():
    draft = _draft()
    repaired = _draft(body="z" * 120)
    issue = (
        "Zitat: Der Rat hat den Haushalt beschlossen | "
        "Befund: Der Befund ist zu knapp und ohne Kontext | "
        "Korrektur: Auf den Beschluss und die Folgen verweisen"
    )
    fake = FakeLLMClient(
        json_responses={
            "summary_fact_check": [
                FactCheckResult(issues=[issue]),
                FactCheckResult(issues=[]),
            ],
            "summary_repair": [repaired],
        }
    )

    outcome = await _gate(draft, fake)

    assert outcome.draft == repaired
    assert outcome.passed is True
    assert outcome.checked is True
    assert outcome.repaired is True
    assert outcome.repair_attempts == 1
    assert [call.role for call in fake.calls] == [
        "summary_fact_check",
        "summary_repair",
        "summary_fact_check",
    ]
    assert issue in fake.calls[1].prompt


async def test_two_successful_repairs_then_pass_record_two_attempts():
    draft = _draft()
    first_repair = _draft(body="y" * 120)
    second_repair = _draft(body="z" * 120)
    fake = FakeLLMClient(
        json_responses={
            "summary_fact_check": [
                FactCheckResult(issues=["Erster Befund"]),
                FactCheckResult(issues=["Zweiter Befund"]),
                FactCheckResult(issues=[]),
            ],
            "summary_repair": [first_repair, second_repair],
        }
    )

    outcome = await _gate(draft, fake)

    assert outcome.draft == second_repair
    assert outcome.passed is True
    assert outcome.checked is True
    assert outcome.repaired is True
    assert outcome.repair_attempts == 2
    assert outcome.issues == ()
    assert [call.role for call in fake.calls] == [
        "summary_fact_check",
        "summary_repair",
        "summary_fact_check",
        "summary_repair",
        "summary_fact_check",
    ]
    assert "x" * 120 in fake.calls[1].prompt
    assert "Erster Befund" in fake.calls[1].prompt
    assert "y" * 120 in fake.calls[3].prompt
    assert "Zweiter Befund" in fake.calls[3].prompt
    assert "z" * 120 in fake.calls[4].prompt


async def test_red_final_check_after_two_rounds_keeps_latest_draft_and_findings():
    draft = _draft()
    first_repair = _draft(body="y" * 120)
    second_repair = _draft(body="z" * 120)
    final_issues = [
        "Zitat: zzz | Befund: nicht belegt | Korrektur: streichen"
    ]
    fake = FakeLLMClient(
        json_responses={
            "summary_fact_check": [
                FactCheckResult(issues=["Erster Befund"]),
                FactCheckResult(issues=["Zweiter Befund"]),
                FactCheckResult(issues=final_issues),
            ],
            "summary_repair": [first_repair, second_repair],
        }
    )

    outcome = await _gate(draft, fake)

    assert outcome.draft == second_repair
    assert outcome.passed is False
    assert outcome.checked is True
    assert outcome.repaired is True
    assert outcome.repair_attempts == 2
    assert outcome.issues == tuple(final_issues)
    assert len(fake.calls) == 5


async def test_topic_brief_and_full_protocol_reach_the_check():
    draft = _draft()
    fake = FakeLLMClient(
        json_responses={"summary_fact_check": [FactCheckResult(issues=[])]}
    )

    outcome = await _gate(draft, fake, briefs=[TOPIC_BRIEF])

    assert outcome.repaired is False
    call = fake.calls[0]
    assert TOPIC_BRIEF.slug in call.prompt
    assert TOPIC_BRIEF.focus in call.prompt
    assert TOPIC_BRIEF.relevance in call.prompt
    assert PROTOCOL_TEXT in call.prompt


@pytest.mark.parametrize(
    "error",
    [
        LLMSchemaError("first check returned bad JSON"),
        LLMTransportError("first check transport failed"),
    ],
    ids=["schema", "transport"],
)
async def test_first_check_technical_failure_is_non_blocking(error):
    draft = _draft()
    fake = FakeLLMClient(
        json_responses={"summary_fact_check": [error]}
    )

    outcome = await _gate(draft, fake)

    assert outcome.draft == draft
    assert outcome.passed is False
    assert outcome.checked is False
    assert outcome.repaired is False
    assert outcome.repair_attempts == 0
    assert len(outcome.issues) == 1
    assert outcome.issues[0].startswith(
        "Technischer Fehler bei der Faktenprüfung:"
    )
    assert str(error) in outcome.issues[0]
    assert [call.role for call in fake.calls] == ["summary_fact_check"]


async def test_repair_technical_failure_keeps_the_red_findings_and_stops_the_loop():
    draft = _draft()
    fake = FakeLLMClient(
        json_responses={
            "summary_fact_check": [FactCheckResult(issues=["Ein Problem"])],
            "summary_repair": [
                LLMSchemaError("repair returned bad JSON")
            ],
        }
    )

    outcome = await _gate(draft, fake)

    assert outcome.draft == draft
    assert outcome.passed is False
    assert outcome.checked is True
    assert outcome.repaired is False
    assert outcome.repair_attempts == 1
    assert outcome.issues[0] == "Ein Problem"
    assert outcome.issues[1].startswith(
        "Technischer Fehler bei der Korrektur:"
    )
    assert "repair returned bad JSON" in outcome.issues[1]
    assert [call.role for call in fake.calls] == [
        "summary_fact_check",
        "summary_repair",
    ]


async def test_final_check_technical_failure_keeps_the_repaired_draft():
    draft = _draft()
    repaired = _draft(body="z" * 120)
    fake = FakeLLMClient(
        json_responses={
            "summary_fact_check": [
                FactCheckResult(issues=["Ein Problem"]),
                LLMTransportError("final check failed"),
            ],
            "summary_repair": [repaired],
        }
    )

    outcome = await _gate(draft, fake)

    assert outcome.draft == repaired
    assert outcome.passed is False
    assert outcome.checked is False
    assert outcome.repaired is True
    assert outcome.repair_attempts == 1
    assert len(outcome.issues) == 1
    assert outcome.issues[0].startswith(
        "Technischer Fehler bei der Faktenprüfung:"
    )
    assert "final check failed" in outcome.issues[0]
    assert [call.role for call in fake.calls] == [
        "summary_fact_check",
        "summary_repair",
        "summary_fact_check",
    ]


async def test_second_repair_technical_failure_keeps_the_first_repaired_draft():
    draft = _draft()
    first_repair = _draft(body="y" * 120)
    fake = FakeLLMClient(
        json_responses={
            "summary_fact_check": [
                FactCheckResult(issues=["Erster Befund"]),
                FactCheckResult(issues=["Zweiter Befund"]),
            ],
            "summary_repair": [
                first_repair,
                LLMSchemaError("second repair failed"),
            ],
        }
    )

    outcome = await _gate(draft, fake)

    assert outcome.draft == first_repair
    assert outcome.passed is False
    assert outcome.checked is True
    assert outcome.repaired is True
    assert outcome.repair_attempts == 2
    assert outcome.issues[0] == "Zweiter Befund"
    assert outcome.issues[1].startswith(
        "Technischer Fehler bei der Korrektur:"
    )
    assert "second repair failed" in outcome.issues[1]
    assert [call.role for call in fake.calls] == [
        "summary_fact_check",
        "summary_repair",
        "summary_fact_check",
        "summary_repair",
    ]


async def test_authentication_failures_at_the_first_check_propagate_immediately():
    fake = FakeLLMClient(
        json_responses={
            "summary_fact_check": [LLMAuthenticationError("Insufficient credits")]
        }
    )

    with pytest.raises(LLMAuthenticationError, match="Insufficient credits"):
        await _gate(_draft(), fake)

    assert len(fake.calls) == 1


async def test_authentication_failures_at_the_repair_propagate_immediately():
    fake = FakeLLMClient(
        json_responses={
            "summary_fact_check": [FactCheckResult(issues=["Ein Problem"])],
            "summary_repair": [
                LLMAuthenticationError("Insufficient credits")
            ],
        }
    )

    with pytest.raises(LLMAuthenticationError, match="Insufficient credits"):
        await _gate(_draft(), fake)

    assert len(fake.calls) == 2


async def test_authentication_failures_at_a_later_check_propagate_immediately():
    fake = FakeLLMClient(
        json_responses={
            "summary_fact_check": [
                FactCheckResult(issues=["Ein Problem"]),
                LLMAuthenticationError("Insufficient credits"),
            ],
            "summary_repair": [_draft()],
        }
    )

    with pytest.raises(LLMAuthenticationError, match="Insufficient credits"):
        await _gate(_draft(), fake)

    assert len(fake.calls) == 3


async def test_unexpected_error_at_the_first_check_propagates():
    fake = FakeLLMClient(
        json_responses={"summary_fact_check": [RuntimeError("boom")]}
    )

    with pytest.raises(RuntimeError, match="boom"):
        await _gate(_draft(), fake)

    assert len(fake.calls) == 1


async def test_unexpected_error_at_the_repair_propagates():
    fake = FakeLLMClient(
        json_responses={
            "summary_fact_check": [FactCheckResult(issues=["Ein Problem"])],
            "summary_repair": [RuntimeError("boom")],
        }
    )

    with pytest.raises(RuntimeError, match="boom"):
        await _gate(_draft(), fake)

    assert len(fake.calls) == 2


def test_fact_check_json_always_emits_all_five_keys():
    assert fact_check_json(passed=True, checked=True) == {
        "passed": True,
        "checked": True,
        "issues": [],
        "repaired": False,
        "repair_attempts": 0,
    }
    assert fact_check_json(
        passed=False,
        checked=True,
        issues=["Zitat: zzz | Befund: nicht belegt | Korrektur: streichen"],
        repaired=True,
        repair_attempts=2,
    ) == {
        "passed": False,
        "checked": True,
        "issues": ["Zitat: zzz | Befund: nicht belegt | Korrektur: streichen"],
        "repaired": True,
        "repair_attempts": 2,
    }


@pytest.mark.parametrize(
    ("report", "passed", "required"),
    [
        ({"passed": True, "checked": True}, True, False),
        ({"passed": False, "checked": True}, False, True),
        ({"passed": False, "checked": False}, False, True),
        ({"passed": True, "checked": False}, True, True),
        ({}, False, False),
        (None, False, False),
    ],
)
def test_persisted_report_predicates_share_one_contract(
    report, passed, required
):
    assert fact_check_passed(report) is passed
    assert review_required(report) is required
