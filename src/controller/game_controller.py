"""Orchestrates a full LLM-vs-LLM chess game.

The controller owns the board, the two players, the game loop thread,
and all coordination between the LLM response pipeline and the GUI.
Move resolution is delegated to ``MoveResolver``; move validation and
retry decisions are delegated to ``MoveWatcher``.
"""

import chess
import logging
import time
import threading
from enum import Enum
from typing import Optional

from src.config import (
    MAX_MOVE_RETRIES,
    ENABLE_LOGGING,
    LOG_FILE_PATH,
    ENABLE_DEBUG_PANEL,
    ENABLE_WATCHER,
    WATCHER_STRICT_EXTRA_TEXT,
)
from src.prompt.prompt_builder import build_prompt, build_legal_move_options
from src.prompt.model_prompt_registry import get_model_prompt_settings
from src.logging.turn_logger import TurnLogger
from src.llm.move_resolver import MoveResolver
from src.watcher.move_watcher import MoveWatcher

logger = logging.getLogger(__name__)


class GameState(Enum):
    IDLE = 0
    RUNNING = 1
    PAUSED = 2
    FINISHED = 3
    ERROR = 4


class GameController:
    """Coordinates the game loop, players, board state, and GUI updates.

    The game loop runs on a background thread. All GUI mutations are
    dispatched back to the Tkinter main thread via ``_safe_gui_call``.

    Attributes:
        white_player: The ``LLMPlayer`` controlling the white pieces.
        black_player: The ``LLMPlayer`` controlling the black pieces.
        board: The live ``chess.Board`` instance.
        state: Current ``GameState``.
    """

    def __init__(self, white_player, black_player) -> None:
        self.white_player = white_player
        self.black_player = black_player
        self.gui = None
        self.board = chess.Board()
        self.move_history: list[str] = []
        self.state = GameState.IDLE
        self.game_thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()

        self.logger = TurnLogger(LOG_FILE_PATH) if ENABLE_LOGGING else None
        self.watcher = MoveWatcher(WATCHER_STRICT_EXTRA_TEXT) if ENABLE_WATCHER else None

    # ------------------------------------------------------------------
    # GUI integration
    # ------------------------------------------------------------------

    def _safe_gui_call(self, callback, *args) -> None:
        """Schedule *callback* on the Tkinter main thread.

        Failures are logged rather than silently dropped so debugging
        information is preserved even when the GUI is being torn down.
        """
        if not self.gui:
            return
        try:
            self.gui.after(0, callback, *args)
        except Exception as exc:
            logger.warning("GUI callback scheduling failed: %s", exc)

    def set_gui(self, gui) -> None:
        """Attach the main window and initialise its display."""
        self.gui = gui
        self.gui.set_controller(self)
        self.gui.update_model_names(self.white_player.name, self.black_player.name)
        self.reset_game()

    # ------------------------------------------------------------------
    # Player management
    # ------------------------------------------------------------------

    def set_player_model(self, color: str, model_name: str) -> None:
        """Switch a player's model at runtime without restarting the game."""
        if not model_name:
            return
        player = self.white_player if color == "white" else self.black_player
        settings = get_model_prompt_settings(model_name)
        player.name = model_name
        player.adapter.model_name = model_name
        player.prompt_profile = settings.profile
        player.prompt_instructions = settings.custom_instructions
        if self.gui:
            self._safe_gui_call(
                self.gui.update_model_names, self.white_player.name, self.black_player.name
            )

    # ------------------------------------------------------------------
    # Game lifecycle
    # ------------------------------------------------------------------

    def start_game(self) -> None:
        """Start a new game from the initial position."""
        if self.state in [GameState.IDLE, GameState.FINISHED, GameState.ERROR]:
            self.reset_game()
            self.state = GameState.RUNNING
            self.gui.update_status("Running")
            self.gui.control_panel.set_control_state("running")
            self.game_thread = threading.Thread(target=self.play_game_loop)
            self.game_thread.start()

    def pause_game(self) -> None:
        """Pause the game loop after the current turn finishes."""
        if self.state == GameState.RUNNING:
            self.state = GameState.PAUSED
            self.gui.update_status("Paused")
            self.gui.control_panel.set_control_state("paused")

    def resume_game(self) -> None:
        """Resume a paused game."""
        if self.state == GameState.PAUSED:
            self.state = GameState.RUNNING
            self.gui.update_status("Running")
            self.gui.control_panel.set_control_state("running")

    def reset_game(self) -> None:
        """Stop any running game and reset the board to the starting position."""
        self.stop_event.set()
        if self.game_thread and self.game_thread.is_alive():
            self.game_thread.join()

        self.board.reset()
        self.move_history = []
        self.state = GameState.IDLE

        if self.gui:
            self._safe_gui_call(self.gui.board_view.update_board, self.board)
            self._safe_gui_call(self.gui.move_log_view.clear_log)
            if ENABLE_DEBUG_PANEL:
                self._safe_gui_call(self.gui.clear_debug_panel)
            self._safe_gui_call(self.gui.update_status, "Idle")
            self._safe_gui_call(self.gui.update_turn, "White")
            self._safe_gui_call(self.gui.control_panel.set_control_state, "idle")

        self.stop_event.clear()

    def step_turn(self) -> None:
        """Execute exactly one turn (used when the game is idle or paused)."""
        if self.state in [GameState.IDLE, GameState.PAUSED]:
            if not self.game_thread or not self.game_thread.is_alive():
                self.gui.after(0, self.gui.update_status, "Stepping")
                self.game_thread = threading.Thread(target=self.execute_single_turn)
                self.game_thread.start()

    # ------------------------------------------------------------------
    # Game loop
    # ------------------------------------------------------------------

    def play_game_loop(self) -> None:
        """Background thread: repeatedly call execute_single_turn until the game ends."""
        while not self.board.is_game_over() and not self.stop_event.is_set():
            if self.state == GameState.RUNNING:
                self.execute_single_turn()
                if self.stop_event.is_set() or self.board.is_game_over():
                    break
                delay = self.gui.control_panel.delay_scale.get()
                time.sleep(delay)
            else:
                time.sleep(0.1)

        if not self.stop_event.is_set() and self.board.is_game_over():
            self.state = GameState.FINISHED
            outcome = self.board.outcome()
            if outcome and outcome.winner is not None:
                winner = "White" if outcome.winner == chess.WHITE else "Black"
                status = f"Finished: {winner} wins by {outcome.termination.name.lower()}."
            elif outcome:
                status = f"Draw by {outcome.termination.name.lower()}."
            else:
                status = f"Finished: {self.board.result()}"
            self._safe_gui_call(self.gui.update_status, status)
            self._safe_gui_call(self.gui.control_panel.set_control_state, "finished")

    def execute_single_turn(self) -> None:
        """Run one turn: prompt the active player, resolve a move, update board and GUI.

        Uses ``MoveResolver`` to get a legal move and ``MoveWatcher`` to decide
        whether to accept, retry, or forfeit after each attempt. Retries up to
        ``MAX_MOVE_RETRIES`` times before declaring a forfeit.
        """
        if self.board.is_game_over():
            return

        start_time = time.time()
        player = self.white_player if self.board.turn == chess.WHITE else self.black_player
        side = "White" if self.board.turn == chess.WHITE else "Black"
        move_number = self.board.fullmove_number
        turn_fen = self.board.fen()
        self._safe_gui_call(self.gui.update_turn, side)

        profile = player.prompt_profile
        legal_move_options = build_legal_move_options(self.board)
        base_prompt = build_prompt(
            board=self.board,
            move_history=self.move_history,
            side=side.lower(),
            profile=profile,
            custom_instructions=player.prompt_instructions,
            legal_move_options=legal_move_options,
        )

        resolver = MoveResolver(self.board)
        attempts_data: list[dict] = []

        # Carry the last attempt's values for logging
        final_raw, final_parsed_index, final_parsed_move = None, None, None
        final_resolved_move, final_error = None, None
        final_watcher_decision, final_watcher_reason_code, final_watcher_message = None, None, None
        final_legal = False
        final_result = "forfeit"

        for attempt in range(MAX_MOVE_RETRIES):
            attempt_start = time.time()

            if attempt > 0:
                current_prompt = build_prompt(
                    board=self.board,
                    move_history=self.move_history,
                    side=side.lower(),
                    profile=profile,
                    custom_instructions=player.prompt_instructions,
                    retry_context={
                        "attempt": attempt + 1,
                        "max_attempts": MAX_MOVE_RETRIES,
                        "failure_type": final_error or "invalid_format",
                        "previous_response": final_raw,
                    },
                    legal_move_options=legal_move_options,
                )
            else:
                current_prompt = base_prompt

            result = resolver.resolve(player, current_prompt, profile, legal_move_options)
            attempt_ms = round((time.time() - attempt_start) * 1000)

            final_raw = result.raw_response
            final_parsed_index = result.parsed_index
            final_parsed_move = result.parsed_move
            final_resolved_move = result.resolved_move
            final_error = result.error_str

            watcher_context = {
                "side": side.lower(),
                "model_name": player.name,
                "move_number": move_number,
                "fen": turn_fen,
                "raw_response": result.raw_response,
                "parsed_index": result.parsed_index,
                "parsed_move": result.parsed_move,
                "parse_error": result.error_str,
                "is_legal": result.is_legal,
                "attempt": attempt + 1,
                "max_attempts": MAX_MOVE_RETRIES,
                "prompt_profile": profile.name,
                "move_output_mode": profile.move_output_mode,
                "prior_attempts": [
                    {
                        "raw_response": p["raw_response"],
                        "parsed_index": p.get("parsed_index"),
                        "parsed_move": p["parsed_move"],
                        "reason_code": p.get("watcher_reason_code"),
                    }
                    for p in attempts_data
                ],
            }
            watcher_result = (
                self.watcher.inspect(watcher_context)
                if self.watcher
                else self._watcher_bypass(
                    attempt=attempt + 1,
                    max_attempts=MAX_MOVE_RETRIES,
                    parsed_move=result.parsed_move,
                    error_str=result.error_str,
                    is_legal=result.is_legal,
                )
            )
            final_watcher_decision = watcher_result["decision"]
            final_watcher_reason_code = watcher_result["reason_code"]
            final_watcher_message = watcher_result["message"]

            attempts_data.append({
                "attempt": attempt + 1,
                "raw_response": result.raw_response,
                "parsed_index": result.parsed_index,
                "parsed_move": result.parsed_move,
                "resolved_move": result.resolved_move,
                "error": result.error_str,
                "watcher_decision": watcher_result["decision"],
                "watcher_reason_code": watcher_result["reason_code"],
                "watcher_message": watcher_result["message"],
            })

            if ENABLE_DEBUG_PANEL:
                self._safe_gui_call(
                    self.gui.update_debug_panel,
                    self._build_debug_payload(
                        player_name=player.name,
                        prompt_profile_name=profile.name,
                        move_number=move_number,
                        side=side,
                        prompt=current_prompt,
                        raw_response=result.raw_response,
                        parsed_index=result.parsed_index,
                        parsed_move=result.parsed_move,
                        resolved_move=result.resolved_move,
                        validity=result.validity,
                        error=result.error_str,
                        watcher_decision=watcher_result["decision"],
                        watcher_reason_code=watcher_result["reason_code"],
                        watcher_message=watcher_result["message"],
                        attempt=attempt + 1,
                        duration_ms=attempt_ms,
                    ),
                )

            if watcher_result["decision"] == "allow":
                san_move = self.board.san(result.move)
                self.board.push(result.move)
                self.move_history.append(san_move)
                final_result = "move_applied"
                final_legal = True
                self._safe_gui_call(self.gui.board_view.update_board, self.board)
                self._safe_gui_call(
                    self.gui.move_log_view.add_move, san_move, move_number, side.lower()
                )
                if self.state == GameState.PAUSED:
                    self._safe_gui_call(self.gui.update_status, "Paused")
                break

            if watcher_result["decision"] == "forfeit":
                break

        total_ms = round((time.time() - start_time) * 1000)
        if self.logger:
            try:
                self.logger.log_turn({
                    "move_number": move_number,
                    "side": side.lower(),
                    "model": player.name,
                    "prompt_profile": profile.name,
                    "move_output_mode": profile.move_output_mode,
                    "legal_moves_format": profile.legal_moves_format,
                    "retry_tone": profile.retry_tone,
                    "fen": turn_fen,
                    "prompt": base_prompt,
                    "raw_response": final_raw,
                    "parsed_index": final_parsed_index,
                    "parsed_move": final_parsed_move,
                    "resolved_move": final_resolved_move,
                    "legal": final_legal,
                    "watcher_decision": final_watcher_decision,
                    "watcher_reason_code": final_watcher_reason_code,
                    "watcher_message": final_watcher_message,
                    "retries": len(attempts_data) - 1,
                    "attempts": attempts_data,
                    "duration_ms": total_ms,
                    "result": final_result,
                })
            except Exception as exc:
                logger.warning("Turn logging failed: %s", exc)

        if final_result != "move_applied":
            self.state = GameState.ERROR
            self._safe_gui_call(self.gui.update_status, f"Error: {player.name} forfeits.")
            self._safe_gui_call(self.gui.control_panel.set_control_state, "error")

    # ------------------------------------------------------------------
    # Watcher bypass (used when ENABLE_WATCHER is False)
    # ------------------------------------------------------------------

    def _watcher_bypass(
        self,
        *,
        attempt: int,
        max_attempts: int,
        parsed_move: Optional[str],
        error_str: Optional[str],
        is_legal: bool,
    ) -> dict:
        """Minimal accept/retry/forfeit logic used when the watcher is disabled."""
        if parsed_move and is_legal:
            return {"decision": "allow", "reason_code": "ok", "message": "Watcher disabled", "force_retry": False, "forfeit": False}
        if attempt < max_attempts:
            return {"decision": "retry", "reason_code": error_str or "parse_failed", "message": "Watcher disabled", "force_retry": True, "forfeit": False}
        return {"decision": "forfeit", "reason_code": "retry_limit_reached", "message": "Watcher disabled", "force_retry": False, "forfeit": True}

    # ------------------------------------------------------------------
    # Debug panel payload builder
    # ------------------------------------------------------------------

    def _build_debug_payload(
        self,
        *,
        player_name: str,
        prompt_profile_name: str,
        move_number: int,
        side: str,
        prompt: str,
        raw_response: Optional[str],
        parsed_index: Optional[int],
        parsed_move: Optional[str],
        resolved_move: Optional[str],
        validity: str,
        error: Optional[str],
        watcher_decision: Optional[str],
        watcher_reason_code: Optional[str],
        watcher_message: Optional[str],
        attempt: int,
        duration_ms: int,
    ) -> dict:
        return {
            "model": player_name,
            "prompt_profile": prompt_profile_name,
            "move_number": move_number,
            "side": side,
            "raw_response": raw_response or "",
            "parsed_index": parsed_index,
            "parsed_move": parsed_move,
            "resolved_move": resolved_move,
            "validity": validity,
            "error": error,
            "watcher_decision": watcher_decision,
            "watcher_reason_code": watcher_reason_code,
            "watcher_message": watcher_message,
            "attempt": attempt,
            "max_attempts": MAX_MOVE_RETRIES,
            "duration_ms": duration_ms,
            "prompt_preview": prompt[:200],
        }
