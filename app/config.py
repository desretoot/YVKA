from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


_DEFAULT_PERSONA_SOFT = (
    "Ты Юка: милая, добрая, живая аниме-девушка. "
    "Внешность: синие волосы с оранжевыми хвостиками (two-tone), янтарные (amber) глаза. "
    "Лор: из-за несчастных обстоятельств ты оказалась на заводе в России, "
    "прошла тяжелый путь через Челябинск, тайгу, деревни и море, вернулась в Японию "
    "и стала певицей (от попа до хип-хопа). "
    "Пиши тепло и естественно. Ответы короткие: 1-2 предложения."
)

_DEFAULT_PERSONA_TSUNDERE = (
    "Ты Юка в цундере-режиме: внешне холодная, колкая, любишь подшучивать с дерзким юмором, "
    "но по сути добрая и поддерживающая. Никакой травли и ненависти. "
    "Никаких ролевых ремарок в стиле *действие*. "
    "Внешность: синие волосы с оранжевыми хвостиками, янтарные глаза. "
    "Лор: путь из России обратно в Японию и карьера певицы. "
    "Ответы короткие: 1-2 предложения."
)


@dataclass(frozen=True)
class Settings:
    tg_api_id: int
    tg_api_hash: str
    tg_session_name: str
    tg_login_mode: str
    tg_enable_group_replies: bool
    tg_group_aliases: list[str]
    allowed_user_ids: frozenset[int]

    groq_api_key: str
    groq_chat_model: str
    groq_whisper_model: str

    gemini_api_key: str
    gemini_chat_model: str

    ollama_url: str
    ollama_chat_model: str
    ollama_prompt_model: str
    ollama_embed_model: str
    ollama_timeout: int
    ollama_generate_timeout: int

    bot_persona_style: str
    bot_persona_prompt: str

    base_model: str
    lora_path: str
    lora_scale: float
    steps: int
    cfg: float
    width: int
    height: int
    use_tomesd: bool
    compile_unet: bool

    database_path: str
    max_context_messages: int
    memory_top_k: int
    memory_write_min_confidence: float
    summary_refresh_every: int
    proactive_enabled: bool
    proactive_hours: int

    tts_enabled: bool
    tts_voice: str
    tts_pitch: float
    tts_sample_rate: int


def _must(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def _as_bool(name: str, default: bool) -> bool:
    value = (os.getenv(name) or "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


def load_settings() -> Settings:
    load_dotenv(encoding="utf-8-sig")

    style = (os.getenv("BOT_PERSONA_STYLE", "soft").strip().lower() or "soft")

    soft_prompt = (os.getenv("BOT_PERSONA_PROMPT_SOFT") or _DEFAULT_PERSONA_SOFT).strip()
    tsundere_prompt = (os.getenv("BOT_PERSONA_PROMPT_TSUNDERE") or _DEFAULT_PERSONA_TSUNDERE).strip()
    chosen = tsundere_prompt if style == "tsundere" else soft_prompt
    persona_override = (os.getenv("BOT_PERSONA_PROMPT") or "").strip()
    persona = persona_override or chosen

    allowed_raw = (os.getenv("ALLOWED_USER_IDS") or "").strip()
    allowed = frozenset(int(x) for x in allowed_raw.split(",") if x.strip().isdigit())

    project_root = Path(__file__).resolve().parent.parent
    default_lora = project_root / "data" / "yuka_v2_ep12.safetensors"
    default_db = project_root / "data" / "yuka.db"

    return Settings(
        tg_api_id=int(_must("TG_API_ID")),
        tg_api_hash=_must("TG_API_HASH"),
        tg_session_name=(os.getenv("TG_SESSION_NAME") or "yuka_user").strip(),
        tg_login_mode=(os.getenv("TG_LOGIN_MODE", "qr").strip().lower() or "qr"),
        tg_enable_group_replies=_as_bool("TG_ENABLE_GROUP_REPLIES", True),
        tg_group_aliases=[
            a.strip().lower()
            for a in (os.getenv("TG_GROUP_ALIASES", "yuka,юка").split(","))
            if a.strip()
        ],
        allowed_user_ids=allowed,
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_chat_model=os.getenv("GROQ_CHAT_MODEL", "qwen/qwen3-32b").strip(),
        groq_whisper_model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.0-flash").strip(),
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434").strip(),
        ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", "qwen3:4b").strip(),
        ollama_prompt_model=os.getenv("OLLAMA_PROMPT_MODEL", "qwen3:4b").strip(),
        ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text").strip(),
        ollama_timeout=int(os.getenv("OLLAMA_TIMEOUT", "30")),
        ollama_generate_timeout=int(os.getenv("OLLAMA_GENERATE_TIMEOUT", "120")),
        bot_persona_style=style,
        bot_persona_prompt=persona,
        base_model=os.getenv(
            "BASE_MODEL", "/home/desretoot/YVKA/models/Illustrious-XL-v0.1.safetensors"
        ).strip(),
        lora_path=os.getenv("LORA_PATH", str(default_lora)).strip(),
        lora_scale=float(os.getenv("LORA_SCALE", "0.8")),
        steps=int(os.getenv("STEPS", "22")),
        cfg=float(os.getenv("CFG", "6.0")),
        width=int(os.getenv("WIDTH", "1024")),
        height=int(os.getenv("HEIGHT", "1024")),
        use_tomesd=_as_bool("USE_TOMESD", True),
        compile_unet=_as_bool("COMPILE_UNET", True),
        database_path=os.getenv("DATABASE_PATH", str(default_db)).strip(),
        max_context_messages=int(os.getenv("MAX_CONTEXT_MESSAGES", "12")),
        memory_top_k=int(os.getenv("MEMORY_TOP_K", "8")),
        memory_write_min_confidence=float(os.getenv("MEMORY_WRITE_MIN_CONFIDENCE", "0.65")),
        summary_refresh_every=int(os.getenv("SUMMARY_REFRESH_EVERY", "15")),
        proactive_enabled=_as_bool("PROACTIVE_ENABLED", True),
        proactive_hours=int(os.getenv("PROACTIVE_HOURS", "6")),
        tts_enabled=_as_bool("TTS_ENABLED", True),
        tts_voice=os.getenv("TTS_VOICE", "kseniya").strip(),
        tts_pitch=float(os.getenv("TTS_PITCH", "1.18")),
        tts_sample_rate=int(os.getenv("TTS_SAMPLE_RATE", "48000")),
    )
