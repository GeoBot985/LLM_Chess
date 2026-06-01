"""Parser for index-mode move selections.

In index mode the model is expected to return a single integer that
corresponds to a numbered entry in the legal move list shown in the prompt.
``parse_move_selection`` extracts that integer and raises
``MoveSelectionParseError`` if no valid integer is found.
"""

import re


class MoveSelectionParseError(ValueError):
    """Raised when a model response cannot be parsed as a valid option number."""

    def __init__(self, message: str, raw_response: str | None = None) -> None:
        super().__init__(message)
        self.raw_response = raw_response


def parse_move_selection(raw_response: str | None) -> dict:
    """Extract a numeric option index from *raw_response*.

    Accepts bare integers (``"3"``) and the ``MOVE_INDEX: 3`` prefix format.

    Returns:
        A dict with ``"raw"`` and ``"parsed_index"`` keys.

    Raises:
        MoveSelectionParseError: If no valid integer can be found.
    """
    normalized = "" if raw_response is None else raw_response.strip()
    if not normalized:
        raise MoveSelectionParseError("No move selection found in model response", raw_response=raw_response)

    bare_integer = re.fullmatch(r"(\d+)", normalized)
    if bare_integer:
        return {
            "raw": raw_response,
            "parsed_index": int(bare_integer.group(1)),
            "parsed_move": None,
        }

    prefixed_integer = re.fullmatch(r"MOVE_INDEX:\s*(\d+)", normalized, flags=re.IGNORECASE)
    if prefixed_integer:
        return {
            "raw": raw_response,
            "parsed_index": int(prefixed_integer.group(1)),
            "parsed_move": None,
        }

    raise MoveSelectionParseError("Invalid move selection format", raw_response=raw_response)
