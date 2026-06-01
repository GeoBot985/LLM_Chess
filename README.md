# LLM Chess

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Two local LLMs play chess against each other with **constrained move selection** — a structural technique that eliminates illegal moves without fine-tuning the model.

---

## The Problem

Raw LLMs fail at chess not because they don't understand the game, but because they generate text that is illegal in the current position: moves for the wrong colour, moves to occupied squares, moves the rules simply don't allow.

The naive fix is to prompt the model harder. The robust fix is **structural**: never let the model invent a move in the first place.

---

## How the Constraint Works

Instead of asking _"what is your move?"_, the controller:

1. Enumerates every legal move for the current position (via `python-chess`).
2. Assigns each move a numbered index and sends the **complete list** to the model.
3. Asks the model to **return a single integer** — its chosen option number.
4. Resolves the integer back to the corresponding UCI move.

Because the model picks from a pre-validated list, it **cannot produce an illegal move**. Invalid index numbers and malformed responses are caught by the `MoveWatcher` and retried (up to `MAX_MOVE_RETRIES` times) with a context-aware error message.

```
┌─────────────────────────────────────────────────────────────────┐
│                        Game Loop (thread)                        │
│                                                                   │
│  ┌──────────────┐     prompt +      ┌──────────────────────┐    │
│  │ GameController│─────legal list──▶│   OllamaAdapter      │    │
│  │              │                   │   (HTTP /api/generate)│    │
│  │  board state │◀────integer N ────│                      │    │
│  │  move history│                   └──────────────────────┘    │
│  └──────┬───────┘                                               │
│         │ N                                                      │
│         ▼                                                        │
│  ┌──────────────┐   resolve     ┌──────────────────────────┐   │
│  │ MoveResolver │───index → UCI▶│  MoveWatcher             │   │
│  │  (fallback   │               │  allow / retry / forfeit │   │
│  │   parsers)   │◀──decision────│                          │   │
│  └──────────────┘               └──────────────────────────┘   │
│         │ allow                                                  │
│         ▼                                                        │
│  board.push(move)  →  GUI update  →  TurnLogger (JSONL)         │
└─────────────────────────────────────────────────────────────────┘
```

The `MoveWatcher` also handles:
- **Extra text** around a valid index (configurable: warn vs. reject)
- **Repeated identical failures** (detected by signature comparison across attempts)
- **Connection / timeout errors** (retried up to the limit, then forfeit)

---

## Before vs After

| Failure mode | Without constraint | With constraint |
|---|---|---|
| Model outputs "I'll play Nf3" | Parse fails → retry | Impossible — model returns `"14"` |
| Move to the same square (e2e2) | Illegal → retry | Impossible — not in legal list |
| Moving the wrong colour's piece | Illegal → retry | Impossible — list is colour-filtered |
| Hallucinating a capture that doesn't exist | Illegal → retry | Impossible — only real captures listed |
| Ambiguous algebraic (e.g. "Nd2") | Parse fails → retry | Impossible — UCI is unambiguous |

In practice the constraint reduces the retry rate from ~40–60% of turns (raw UCI prompting on 3B models) to near zero for well-behaved models, and to a handful of out-of-range selections for weaker ones.

---

## Project Structure

```
llm-chess/
├── src/
│   ├── config.py                # All settings — env-var overridable
│   ├── controller/
│   │   └── game_controller.py   # Game loop, threading, GUI dispatch
│   ├── gui/                     # Tkinter board, move log, debug panel
│   ├── llm/
│   │   ├── ollama_adapter.py    # HTTP client for Ollama
│   │   ├── player.py            # LLMPlayer dataclass
│   │   ├── move_parser.py       # Index-mode response parser
│   │   └── move_resolver.py     # Resolves raw text → legal chess.Move
│   ├── logging/
│   │   └── turn_logger.py       # Per-turn JSONL logging
│   ├── prompt/
│   │   ├── prompt_profiles.py   # Formatting/output-mode config bundles
│   │   ├── prompt_builder.py    # Assembles the full prompt string
│   │   └── model_prompt_registry.py  # Per-model profile overrides
│   └── watcher/
│       └── move_watcher.py      # Allow / retry / forfeit decisions
├── tests/                       # 50 pytest tests — no Ollama required
├── runtime/
│   └── logs/                    # JSONL turn logs (gitignored)
├── scripts/
│   └── consolidate_code.py      # Dev utility
├── .env.example                 # Documented config defaults
├── .gitignore
├── LICENSE                      # MIT
├── README.md
├── pyproject.toml
├── requirements.txt
└── run.py                       # Entry point
```

---

## Requirements

- Python 3.11+
- [Ollama](https://ollama.ai) running locally with at least one model pulled

---

## Installation

```bash
git clone https://github.com/GConradie/llm-chess.git
cd llm-chess
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Pull the default models (or any models you prefer):

```bash
ollama pull qwen2.5:3b
ollama pull llama3.2:3b
```

---

## Configuration

Copy `.env.example` to `.env` and edit as needed:

```bash
cp .env.example .env
```

Key settings:

| Variable | Default | Description |
|---|---|---|
| `WHITE_MODEL_NAME` | `qwen2.5:3b` | Ollama model for White |
| `BLACK_MODEL_NAME` | `llama3.2:3b` | Ollama model for Black |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `MAX_MOVE_RETRIES` | `5` | Retry attempts before forfeit |
| `WHITE_PROMPT_PROFILE` | `DEFAULT_STRICT` | Prompt layout for White |
| `BLACK_PROMPT_PROFILE` | `READABLE_BOARD` | Prompt layout for Black |
| `ENABLE_WATCHER` | `true` | Enable the MoveWatcher |
| `ENABLE_LOGGING` | `true` | Write JSONL turn logs |
| `ENABLE_DEBUG_PANEL` | `true` | Show per-attempt debug panel |

Available prompt profiles: `DEFAULT_STRICT`, `READABLE_BOARD`, `COMPACT_HARDLINE`, `GEMMA_UCI_HARDLINE`

---

## Usage

```bash
python run.py
```

Or after `pip install -e .`:

```bash
llm-chess
```

Use the GUI controls to start, pause, step through individual turns, or reset. The model selectors let you swap either player's model between games without restarting.

The **debug panel** shows every attempt in real time: the raw model response, the parsed index, the resolved move, the watcher decision, and the round-trip latency.

---

## Testing

```bash
pytest
```

The test suite (50 tests) covers the constraint pipeline — watcher, resolver, parser, controller — without requiring Ollama or a display. The GUI smoke test is automatically skipped in headless environments.

---

## Logging

When `ENABLE_LOGGING=true`, each turn is appended as a JSON object to `runtime/logs/game_log.jsonl`. Each record includes:

- FEN at the start of the turn
- Full prompt sent to the model
- Raw response, parsed index, resolved move
- Watcher decision and reason code
- Retry count and per-attempt breakdown
- Total round-trip duration (ms)

This is useful for analysing model behaviour, comparing profiles, and measuring constraint effectiveness across games.

---

## Limitations

- **Requires Ollama** running locally — no cloud API support yet.
- **GUI is Tkinter** — functional but not polished; headless/batch mode is not exposed.
- **Index selection adds prompt tokens** — the full legal move list (up to ~218 entries) is included in every prompt, which can push context length for very small models.
- **Single game at a time** — no multi-game orchestration or tournament mode.
- **No time controls** — turn latency depends entirely on model inference speed.

---

## Future Work

- **Additional backends** — OpenAI-compatible endpoints, llama.cpp server, Hugging Face Inference API
- **Batch / headless mode** — run N games without a GUI and write aggregate statistics
- **Tournament bracket** — round-robin across a configurable model list with ELO tracking
- **Better UI** — PySide6 or a web frontend (FastAPI + React) for remote access
- **Smarter retry prompting** — include the previous attempt's specific illegal move and explain why it failed in game terms

---

## Design Notes

**Why index selection instead of filtering UCI output?**  
Filtering is fragile: it requires correctly parsing whatever the model produces, which varies by model and prompt. Index selection is a structural guarantee — the model cannot output something outside the list.

**Why a separate MoveWatcher?**  
The watcher separates _policy_ (what to do with a bad response) from _mechanism_ (resolving text to a move). This makes retry behaviour independently testable and configurable without touching the game loop.

**Why Tkinter?**  
Zero dependencies beyond the stdlib, ships with Python, and is sufficient for a real-time board display with threaded move generation.

---

## License

[MIT](LICENSE)
