"""Resolves raw LLM text responses into legal chess moves.

Supports two output modes:
- ``index``: the model picks a numbered option from a pre-built legal move list
- ``uci``: the model outputs a UCI string directly, with SAN/piece-square/
  destination-square fallback parsers for graceful degradation
"""

import re
import logging
from dataclasses import dataclass
from typing import Optional

import chess

from src.llm.ollama_adapter import MoveParseError
from src.llm.move_parser import MoveSelectionParseError, parse_move_selection
from src.prompt.prompt_profiles import PromptProfile

logger = logging.getLogger(__name__)


@dataclass
class MoveAttemptResult:
    """Structured outcome of a single move-resolution attempt."""

    raw_response: Optional[str]
    parsed_index: Optional[int]
    parsed_move: Optional[str]
    resolved_move: Optional[str]
    move: Optional[chess.Move]
    is_legal: bool
    error_str: Optional[str]
    validity: str  # "Legal" | "Illegal" | "Error"


class MoveResolver:
    """Converts a raw LLM response into a verified legal chess move.

    The resolver is stateless with respect to game history — it only needs
    the current board to check move legality and run fallback parsers.

    Typical call sequence per turn attempt::

        resolver = MoveResolver(board)
        result = resolver.resolve(player, prompt, profile, legal_move_options)
        if result.is_legal:
            board.push(result.move)
    """

    def __init__(self, board: chess.Board) -> None:
        self.board = board

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def resolve(
        self,
        player,
        prompt: str,
        profile: PromptProfile,
        legal_move_options: list[dict],
    ) -> MoveAttemptResult:
        """Ask *player* for a move and resolve it to a legal ``chess.Move``.

        All exceptions are caught internally and converted to an error-state
        ``MoveAttemptResult`` so the caller's retry loop stays clean.
        """
        try:
            return self._do_resolve(player, prompt, profile, legal_move_options)
        except MoveSelectionParseError as exc:
            return self._error_result(exc.raw_response, self._classify(exc))
        except MoveParseError as exc:
            return self._handle_parse_error(exc)
        except Exception as exc:
            logger.debug("Unexpected error during move resolution: %s", exc)
            return self._error_result(None, self._classify(exc))

    # ------------------------------------------------------------------
    # Internal resolution paths
    # ------------------------------------------------------------------

    def _do_resolve(
        self,
        player,
        prompt: str,
        profile: PromptProfile,
        legal_move_options: list[dict],
    ) -> MoveAttemptResult:
        if profile.move_output_mode == "index":
            return self._resolve_index_mode(player, prompt, legal_move_options)
        return self._resolve_uci_mode(player, prompt)

    def _resolve_index_mode(
        self, player, prompt: str, legal_move_options: list[dict]
    ) -> MoveAttemptResult:
        raw_response = player.adapter.get_response(prompt)
        parsed = parse_move_selection(raw_response)
        parsed_index = parsed["parsed_index"]

        try:
            resolved_uci = self._index_to_uci(parsed_index, legal_move_options)
        except IndexError:
            return MoveAttemptResult(
                raw_response=raw_response,
                parsed_index=parsed_index,
                parsed_move=None,
                resolved_move=None,
                move=None,
                is_legal=False,
                error_str="selection_out_of_range",
                validity="Error",
            )

        move = chess.Move.from_uci(resolved_uci)
        is_legal = move in self.board.legal_moves
        return MoveAttemptResult(
            raw_response=raw_response,
            parsed_index=parsed_index,
            parsed_move=resolved_uci,
            resolved_move=resolved_uci,
            move=move if is_legal else None,
            is_legal=is_legal,
            error_str=None if is_legal else "resolved_move_illegal",
            validity="Legal" if is_legal else "Illegal",
        )

    def _resolve_uci_mode(self, player, prompt: str) -> MoveAttemptResult:
        move_data = player.adapter.get_move(prompt)
        raw_response = move_data["raw"]
        parsed_move = move_data["parsed"]
        move = chess.Move.from_uci(parsed_move)
        is_legal = move in self.board.legal_moves
        return MoveAttemptResult(
            raw_response=raw_response,
            parsed_index=None,
            parsed_move=parsed_move,
            resolved_move=parsed_move,
            move=move if is_legal else None,
            is_legal=is_legal,
            error_str=None if is_legal else "illegal_move",
            validity="Legal" if is_legal else "Illegal",
        )

    def _handle_parse_error(self, exc: MoveParseError) -> MoveAttemptResult:
        """Apply SAN / piece-square / destination-square fallback parsers."""
        raw = exc.raw_response
        move = self._try_san(raw) or self._try_piece_square(raw) or self._try_unique_destination(raw)
        if move is not None:
            is_legal = move in self.board.legal_moves
            return MoveAttemptResult(
                raw_response=raw,
                parsed_index=None,
                parsed_move=move.uci(),
                resolved_move=move.uci(),
                move=move if is_legal else None,
                is_legal=is_legal,
                error_str=None if is_legal else "illegal_move",
                validity="Legal" if is_legal else "Illegal",
            )
        return self._error_result(raw, self._classify(exc))

    # ------------------------------------------------------------------
    # Fallback parsers
    # ------------------------------------------------------------------

    def _try_san(self, raw: Optional[str]) -> Optional[chess.Move]:
        """Try to parse *raw* as a SAN string with common noise stripped."""
        if not raw:
            return None
        base = raw.strip()
        for candidate in {
            base,
            base.strip("\"'"),
            base.rstrip(".!,;:"),
            base.rstrip("+#"),
            base.rstrip("+#").rstrip(".!,;:"),
        }:
            if not candidate:
                continue
            try:
                return self.board.parse_san(candidate)
            except ValueError:
                continue
        return None

    def _try_piece_square(self, raw: Optional[str]) -> Optional[chess.Move]:
        """Match patterns like ``Nf3`` or ``xd5`` to a uniquely determined legal move."""
        if not raw:
            return None
        candidate = raw.strip().strip("\"'").rstrip(".!,;:").rstrip("+#")
        m = re.fullmatch(r"([KQRBN])?x?([a-h][1-8])", candidate)
        if not m:
            return None
        piece_sym, target_sq = m.groups()
        piece_type = chess.PIECE_SYMBOLS.index(piece_sym.lower()) if piece_sym else None
        matches = [
            move for move in self.board.legal_moves
            if chess.square_name(move.to_square) == target_sq
            and (
                piece_type is None
                or (
                    (p := self.board.piece_at(move.from_square)) is not None
                    and p.piece_type == piece_type
                )
            )
        ]
        return matches[0] if len(matches) == 1 else None

    def _try_unique_destination(self, raw: Optional[str]) -> Optional[chess.Move]:
        """If *raw* is a bare square name (e.g. ``e4``) with exactly one legal move
        to or from that square, return that move."""
        if not raw:
            return None
        sq = raw.strip().lower()
        if len(sq) != 2 or sq[0] not in "abcdefgh" or sq[1] not in "12345678":
            return None
        to_matches = [m for m in self.board.legal_moves if chess.square_name(m.to_square) == sq]
        if len(to_matches) == 1:
            return to_matches[0]
        from_matches = [m for m in self.board.legal_moves if chess.square_name(m.from_square) == sq]
        return from_matches[0] if len(from_matches) == 1 else None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _index_to_uci(parsed_index: int, legal_move_options: list[dict]) -> str:
        if parsed_index < 1 or parsed_index > len(legal_move_options):
            raise IndexError("Move selection is out of range")
        return str(legal_move_options[parsed_index - 1]["uci"])

    @staticmethod
    def _classify(exc: Exception) -> str:
        """Map an exception to a watcher-compatible error-code string."""
        if isinstance(exc, TimeoutError):
            return "timeout"
        if isinstance(exc, ConnectionError):
            return "connection_error"
        if isinstance(exc, ValueError):
            msg = str(exc).lower()
            if "selection" in msg or "option number" in msg:
                return "invalid_selection_format"
            if "uci" in msg:
                return "no_uci_found"
            return "invalid_format"
        if isinstance(exc, chess.InvalidMoveError):
            return "invalid_format"
        return "invalid_format"

    @staticmethod
    def _error_result(raw: Optional[str], error_str: str) -> MoveAttemptResult:
        return MoveAttemptResult(
            raw_response=raw,
            parsed_index=None,
            parsed_move=None,
            resolved_move=None,
            move=None,
            is_legal=False,
            error_str=error_str,
            validity="Error",
        )
