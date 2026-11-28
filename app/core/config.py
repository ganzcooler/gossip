import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
env_path = Path(__file__).resolve().parent.parent.parent / ".env"
load_dotenv(env_path)

# Database
DB_HOST = os.getenv("DB_HOST", "postgres")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "gossip")
DB_USER = os.getenv("DB_USER", "gossip_user")
DB_PASSWORD = os.getenv("DB_PASSWORD", "secure_password")
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"postgresql+asyncpg://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# API Keys
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# SessionNet
SESSIONNET_BASE_URL = os.getenv(
    "SESSIONNET_BASE_URL",
    "https://sessionnet.owl-it.de/rosdorf/BI/"
)

# Traefik
TRAEFIK_HOST = os.getenv("TRAEFIK_HOST", "gossip.localhost")

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Directories (for bind mounts)
ARTICLES_DIR = Path(os.getenv("ARTICLES_DIR", "/app/articles"))
LOGS_DIR = Path(os.getenv("LOGS_DIR", "/app/logs"))


# --- OpenRouter ---
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_TEXT_MODEL = os.getenv(
    "OPENROUTER_TEXT_MODEL", "deepseek/deepseek-v4.1-flash-1017"
)
OPENROUTER_IMAGE_MODEL = os.getenv(
    "OPENROUTER_IMAGE_MODEL", "bytedance-seed/seedream-5-0-flash"
)
OPENROUTER_DECISION_MODEL = os.getenv(
    "OPENROUTER_DECISION_MODEL", "typesafe/jev-1.14"
)
OPENROUTER_DECISIONS_URL = os.getenv(
    "OPENROUTER_DECISIONS_URL",
    "https://openrouter.ai/api/alpha/decisions",
)


def _artifact_threshold(name: str, default: str) -> float:
    value = float(os.getenv(name, default))
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0.0 and 1.0")
    return value


IMAGE_ARTIFACT_THRESHOLDS = {
    "border_or_blank_area": _artifact_threshold(
        "IMAGE_ARTIFACT_BORDER_OR_BLANK_AREA_THRESHOLD", "0.5"
    ),
    "panel_or_seam": _artifact_threshold(
        "IMAGE_ARTIFACT_PANEL_OR_SEAM_THRESHOLD", "0.5"
    ),
    "watermark_or_overlay": _artifact_threshold(
        "IMAGE_ARTIFACT_WATERMARK_OR_OVERLAY_THRESHOLD", "0.8"
    ),
    "rotation": _artifact_threshold(
        "IMAGE_ARTIFACT_ROTATION_THRESHOLD", "0.6"
    ),
    "minor": _artifact_threshold(
        "IMAGE_ARTIFACT_MINOR_THRESHOLD", "0.5"
    ),
}
OPENROUTER_REASONING_EFFORT = os.getenv("OPENROUTER_REASONING_EFFORT", "max")
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "https://gossip.dano1.de")
OPENROUTER_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "Gossip")

# --- Fact check ---


def _positive_int(name: str, default: str) -> int:
    value = int(os.getenv(name, default))
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


FACT_CHECK_PROTOCOL_CHAR_LIMIT = _positive_int(
    "FACT_CHECK_PROTOCOL_CHAR_LIMIT", "200000"
)


# --- API Call Settings ---
API_CALL_DELAY_SECONDS = 1


def load_openrouter_api_key():
    """Loads the OpenRouter API key from environment variables."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY not found in .env file or environment variables."
        )
    return api_key
