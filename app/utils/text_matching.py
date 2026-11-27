"""Shared whitespace-normalised text matching for source anchors."""

__all__ = ["normalise_with_offsets"]


def normalise_with_offsets(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace and remember the original offset of every character."""
    characters: list[str] = []
    offsets: list[int] = []
    index = 0
    length = len(text)

    while index < length:
        if text[index].isspace():
            index += 1
            continue
        if characters:
            characters.append(" ")
            offsets.append(index - 1)
        while index < length and not text[index].isspace():
            characters.append(text[index])
            offsets.append(index)
            index += 1

    return "".join(characters), offsets
