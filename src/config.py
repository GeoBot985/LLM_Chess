import os
from dotenv import load_dotenv

load_dotenv()

WHITE_MODEL_NAME = os.getenv("WHITE_MODEL_NAME", "qwen2.5:3b")
BLACK_MODEL_NAME = os.getenv("BLACK_MODEL_NAME", "llama3.2:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL_TIMEOUT_SECONDS = int(os.getenv("MODEL_TIMEOUT_SECONDS", "60"))
MAX_MOVE_RETRIES = int(os.getenv("MAX_MOVE_RETRIES", "5"))

# Prompt profile selection
WHITE_PROMPT_PROFILE = os.getenv("WHITE_PROMPT_PROFILE", "DEFAULT_STRICT")
BLACK_PROMPT_PROFILE = os.getenv("BLACK_PROMPT_PROFILE", "READABLE_BOARD")

# GUI settings
DEFAULT_MOVE_DELAY = float(os.getenv("DEFAULT_MOVE_DELAY", "1.0"))
LIGHT_SQUARE_COLOR = os.getenv("LIGHT_SQUARE_COLOR", "#f0d9b5")
DARK_SQUARE_COLOR = os.getenv("DARK_SQUARE_COLOR", "#b58863")

# Observability settings
ENABLE_LOGGING = os.getenv("ENABLE_LOGGING", "true").lower() == "true"
LOG_FILE_PATH = os.getenv("LOG_FILE_PATH", "runtime/logs/game_log.jsonl")
ENABLE_DEBUG_PANEL = os.getenv("ENABLE_DEBUG_PANEL", "true").lower() == "true"

# Watcher settings
ENABLE_WATCHER = os.getenv("ENABLE_WATCHER", "true").lower() == "true"
WATCHER_STRICT_EXTRA_TEXT = os.getenv("WATCHER_STRICT_EXTRA_TEXT", "false").lower() == "true"
