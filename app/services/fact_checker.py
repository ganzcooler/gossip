"""Bounded, non-blocking Faktenprüfung correction loop.

Summary and topic content paths call the same functions with distinct role
names. A red check starts at most two Korrektur rounds, each followed by a
fresh check. A still-red final check returns the latest repaired draft with the
open Prüfbefunde; content findings never fail the Beitrag. The check and repair
calls receive the draft, the relevant briefs, the Quellenanker excerpts and the
full protocol text so the model can verify statements beyond the retrieved
excerpts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from app.core.post_models import (
    FactCheckResult,
    SourceExcerpt,
    SummaryBrief,
    TopicBrief,
)
from app.core.post_prompts import build_fact_check_prompt, build_repair_prompt
from app.services.llm_client import (
    LLMAuthenticationError,
    LLMClient,
    LLMError,
)

DEFAULT_FACT_CHECK_ROLE = "fact_check"
DEFAULT_REPAIR_ROLE = "repair"


@dataclass(frozen=True)
class FactCheckOutcome:
    """The draft to persist and the independent fact-check metadata."""

    draft: BaseModel
    passed: bool = False
    checked: bool = False
    repaired: bool = False
    repair_attempts: int = 0
    issues: tuple[str, ...] = field(default_factory=tuple)


class FactCheckError(Exception):
    """A technical fact-check or repair call could not complete."""

    def __init__(
        self,
        message: str,
        *,
        step: str,
        issues: Sequence[str] = (),
    ):
        super().__init__(message)
        self.step = step
        self.issues = list(issues)


async def _generate(
    llm: LLMClient,
    *,
    role: str,
    prompt: str,
    schema: type[BaseModel],
    step: str,
) -> BaseModel:
    try:
        response = await llm.generate_json(
            role=role, prompt=prompt, schema=schema
        )
        if isinstance(response, schema):
            return response
        return schema.model_validate(response)
    except LLMAuthenticationError:
        raise
    except (LLMError, ValidationError, TypeError, ValueError) as exc:
        raise FactCheckError(
            f"{step} call failed: {exc}", step=step
        ) from exc


async def _check(
    draft: BaseModel,
    excerpts: Sequence[SourceExcerpt],
    llm: LLMClient,
    *,
    briefs: Sequence[SummaryBrief | TopicBrief],
    protocol_text: str,
    role: str,
) -> FactCheckResult:
    prompt = build_fact_check_prompt(
        draft=draft,
        briefs=briefs,
        excerpts=excerpts,
        protocol_text=protocol_text,
    )
    response = await _generate(
        llm,
        role=role,
        prompt=prompt,
        schema=FactCheckResult,
        step="fact_check",
    )
    assert isinstance(response, FactCheckResult)
    return response


async def _repair(
    draft: BaseModel,
    issues: Sequence[str],
    excerpts: Sequence[SourceExcerpt],
    llm: LLMClient,
    *,
    briefs: Sequence[SummaryBrief | TopicBrief],
    protocol_text: str,
    role: str,
    draft_schema: type[BaseModel],
) -> BaseModel:
    prompt = build_repair_prompt(
        draft=draft,
        issues=issues,
        briefs=briefs,
        excerpts=excerpts,
        protocol_text=protocol_text,
    )
    return await _generate(
        llm,
        role=role,
        prompt=prompt,
        schema=draft_schema,
        step="repair",
    )


async def enforce_fact_check(
    draft: BaseModel,
    excerpts: Sequence[SourceExcerpt],
    llm: LLMClient,
    *,
    draft_schema: type[BaseModel],
    briefs: Sequence[SummaryBrief | TopicBrief],
    protocol_text: str,
    fact_check_role: str = DEFAULT_FACT_CHECK_ROLE,
    repair_role: str = DEFAULT_REPAIR_ROLE,
) -> FactCheckOutcome:
    """Run the bounded correction loop and return the draft to persist.

    The first check runs against ``draft``. A red check starts at most two
    Korrektur rounds, each followed by a fresh check. A still-red final check
    returns the latest repaired draft with the open Prüfbefunde instead of
    raising. ``FactCheckError`` (with ``.step`` set to ``fact_check`` or
    ``repair``) means a technical call failure could not complete.
    """
    result = await _check(
        draft,
        excerpts,
        llm,
        briefs=briefs,
        protocol_text=protocol_text,
        role=fact_check_role,
    )
    if result.passed:
        return FactCheckOutcome(
            draft=draft,
            passed=True,
            checked=True,
        )

    current = draft
    repair_attempts = 0
    while repair_attempts < 2:
        current = await _repair(
            current,
            result.issues,
            excerpts,
            llm,
            briefs=briefs,
            protocol_text=protocol_text,
            role=repair_role,
            draft_schema=draft_schema,
        )
        repair_attempts += 1
        result = await _check(
            current,
            excerpts,
            llm,
            briefs=briefs,
            protocol_text=protocol_text,
            role=fact_check_role,
        )
        if result.passed:
            return FactCheckOutcome(
                draft=current,
                passed=True,
                checked=True,
                repaired=True,
                repair_attempts=repair_attempts,
            )

    return FactCheckOutcome(
        draft=current,
        passed=False,
        checked=True,
        repaired=True,
        repair_attempts=repair_attempts,
        issues=tuple(result.issues),
    )


def fact_check_json(
    *,
    passed: bool,
    checked: bool,
    issues: Sequence[str] = (),
    repaired: bool = False,
    repair_attempts: int = 0,
) -> dict[str, Any]:
    """Build the deterministic ``post.fact_check_json`` payload."""
    return {
        "passed": passed,
        "checked": checked,
        "issues": list(issues),
        "repaired": repaired,
        "repair_attempts": repair_attempts,
    }


__all__ = [
    "DEFAULT_FACT_CHECK_ROLE",
    "DEFAULT_REPAIR_ROLE",
    "FactCheckError",
    "FactCheckOutcome",
    "enforce_fact_check",
    "fact_check_json",
]
