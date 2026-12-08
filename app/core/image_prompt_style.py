"""Shared positive style wording for image prompts.

The visual-prompt writers and the provider-facing suffixes describe the target
composition with the same sentence so the two layers cannot drift apart.
"""

POSITIVE_SINGLE_SCENE_DESCRIPTION = (
    "One single, continuous scene that fills the entire frame edge to edge, "
    "with natural detail continuing across the whole image."
)

__all__ = ["POSITIVE_SINGLE_SCENE_DESCRIPTION"]
