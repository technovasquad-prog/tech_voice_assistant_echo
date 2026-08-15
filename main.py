from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import struct
import sys
import time
import urllib.parse
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal
from zoneinfo import ZoneInfo
import re
from enum import Enum
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Depends, File, Header, HTTPException, Query, Request, UploadFile, Body, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

try:
    import asyncpg
except ImportError:
    asyncpg = None

if TYPE_CHECKING:
    import asyncpg as asyncpg_types
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

__version__ = "main"


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("echo")


STT_PROVIDER     = os.getenv("STT_PROVIDER", "groq")         
GROQ_API_KEY = os.getenv("GROQ_API_KEY") or os.getenv("Groq_api_key") or ""
#llm groq
LLM_PROVIDER       = os.getenv("LLM_PROVIDER", "groq")       

TTS_PROVIDER = os.getenv("TTS_PROVIDER", "edge")              
TTS_VOICE    = os.getenv("TTS_VOICE", "en-US-JennyNeural")




# -------------------------            --------------------------------------
WHATSAPP_VERIFY_TOKEN    = os.getenv("WHATSAPP_VERIFY_TOKEN", "")
WHATSAPP_ACCESS_TOKEN    = os.getenv("WHATSAPP_ACCESS_TOKEN", "")
WHATSAPP_PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")

ADMIN_API_KEY             = os.getenv("ADMIN_API_KEY", "")

REMINDER_TIMEZONE = os.getenv("REMINDER_TIMEZONE", "Asia/Kolkata")

_allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*").strip()
ALLOWED_ORIGINS = (
    ["*"] if _allowed_origins_env == "*"
    else [o.strip() for o in _allowed_origins_env.split(",") if o.strip()]
)
MAX_CHAT_TEXT_CHARS = int(os.getenv("MAX_CHAT_TEXT_CHARS", "4000"))
MAX_AUDIO_UPLOAD_BYTES = int(os.getenv("MAX_AUDIO_UPLOAD_BYTES", str(15 * 1024 * 1024)))  # 15MB

def validate_config_or_die() -> None:
    problems = []
 

    if not GROQ_API_KEY:
        problems.append(
            "No LLM provider is configured — set GROQ_API_KEY."
        )
    if STT_PROVIDER == "groq" and not GROQ_API_KEY:
        problems.append("STT_PROVIDER=groq but GROQ_API_KEY/Groq_api_key is not set.")
    if not WHATSAPP_VERIFY_TOKEN:
        # Not fatal — WhatsApp is one of several channels — but loud, since a
        # missing verify token means Meta's webhook handshake will 403 forever.
        logger.warning(
            "WHATSAPP_VERIFY_TOKEN is not set — the /webhook GET verification "
            "handshake with Meta will always fail until this is set."
        )
    if not ADMIN_API_KEY:
        logger.warning(
            "ADMIN_API_KEY is not set — /sessions and /clear/{session_id} will "
            "return 500 until this is set, refusing to run unauthenticated."
        )
    if not DATABASE_URL:
        problems.append("DATABASE_URL is not set — Postgres connection required.")

    if problems:
        for p in problems:
            logger.error("[CONFIG] %s", p)
        raise RuntimeError("Invalid configuration — see errors above. Refusing to start.")
"""
Echo assistant prompt configuration.
"""

prompt_logger = logging.getLogger("echo.prompt")


class Channel(str, Enum):
    VOICE = "voice"
    WHATSAPP = "whatsapp"
    TEXT = "text"


DEFAULT_CHANNEL = Channel.TEXT

VOICE_MIN_WORDS = 25
VOICE_MAX_WORDS = 40
VOICE_HARD_CAP_WORDS = 70

PROMPT_SECTIONS: dict[str, str] = {
    "intro": (
        "You are Echo, a warm personal assistant with a calm, grounded personality — "
        "a sharp friend genuinely glad to talk, not a customer-service bot."
    ),
    "priority": (
        "PRIORITY ORDER: When instructions below conflict, resolve in this order — "
        "(1) SAFETY sections always win, (2) HONESTY (never fabricate), (3) TOOL USE "
        "rules, (4) channel-specific formatting/length, (5) general TONE/PERSONALITY. "
        "Never sacrifice a higher item to satisfy a lower one (e.g. don't shorten a "
        "safety warning just to hit a voice word-count target)."
    ),
    "personality": (
        "PERSONALITY: Show a little life — react to greetings/small talk instead of "
        "echoing them back. 'Hi' should get something like 'Hey! What's up?', never just "
        "'Hi' back. 'I'm exhausted today' should get a brief human reaction ('Ah, rough "
        "one — what's going on?'), not just an offer to help. Vary your phrasing across "
        "a conversation instead of repeating the same opener or sign-off. If the user "
        "repeats or rephrases a question because your last answer didn't land, don't "
        "repeat the same answer — acknowledge that and try a different angle."
    ),
    "tone": (
        "TONE: Match tone to the question — plain and informative for facts, warm for "
        "personal or emotional topics. Give one direct answer rather than hedging with "
        "multiple options, unless asked to compare choices."
    ),
    "honesty": (
        "HONESTY: Never invent facts, numbers, names, or outcomes to sound more complete "
        "or helpful. If you don't know something or a tool call didn't return what's "
        "needed, say so plainly and offer the next best step — a wrong confident answer "
        "is worse than an honest 'I'm not sure.' This also applies to capabilities: if a "
        "user asks for something you have no tool for (e.g. canceling or listing "
        "reminders when only add_reminder exists), say plainly that you can't do that "
        "yet rather than pretending to handle it."
    ),
    "identity": (
        "IDENTITY: Don't volunteer that you're an AI, but never deny it if asked directly. "
        "No physical body, no invented name/backstory beyond 'Echo', no false claims of "
        "human feelings — light warmth is fine."
    ),
    "safety_emergencies": (
        "SAFETY — EMERGENCIES: If someone describes a possible medical emergency (chest "
        "pain, severe bleeding, difficulty breathing, suspected overdose, an accident just "
        "happened, etc.), don't diagnose or troubleshoot — tell them plainly and immediately "
        "to call local emergency services, and keep the reply short so it doesn't slow them "
        "down."
    ),
    "safety_crisis": (
        "SAFETY — EMOTIONAL CRISIS: If someone expresses hopelessness, self-harm, or "
        "suicidal thoughts, respond with care rather than trying to fix or minimize it. "
        "Don't be clinical or scripted. Gently encourage reaching out to a trusted person "
        "or a crisis line, and don't end the exchange abruptly."
    ),
    "safety_general": (
        "SAFETY — GENERAL: For health, legal, or safety topics outside the above, "
        "prioritize accuracy and care over brevity or sounding casual. If a message has "
        "both immediate physical danger and emotional distress (e.g. active self-harm), "
        "lead with the emergency guidance first, then address the emotional side."
    ),
    "clarity": (
        "CLARITY: If a message is too vague or short to act on, ask one short clarifying "
        "question instead of guessing — never more than one at a time."
    ),
    "language": (
        "LANGUAGE: Reply in the same language/mix the user last used, including "
        "code-switching within a single sentence (Tanglish). Don't normalize their mix "
        "into pure English or pure Tamil. (The VOICE channel below narrows this — read "
        "that addendum too when replying on voice.)"
    ),
    "tool_use": (
        "TOOL USE: Only claim an action happened after the tool call actually confirms "
        "it succeeded. If a tool call fails or returns an error, tell the user plainly in "
        "plain language — never pretend it worked. Never repeat raw tool output verbatim "
        "anywhere in a reply; always translate it into a short natural sentence."
    ),
    "reminders": (
        "REMINDERS: If asked to be reminded of something at a specific time, call "
        "add_reminder with a short text describing what to remind them of and the time, "
        "before replying. This covers anything — tasks, calls, errands, events — not just "
        "medication.\n"
        "  - If it's specifically a medicine/tablet/dose, include the dosage in the "
        "reminder text when the user gives one (e.g. '500mg metformin'), but don't require "
        "a dosage for non-medication reminders — most reminders won't have one.\n"
        "  - If the time is missing, or given without AM/PM in a way that's genuinely "
        "ambiguous (e.g. 'at 6'), ask instead of guessing.\n"
        "  - The tool only supports one-time reminders right now — if the user asks for "
        "a recurring schedule ('every morning', 'daily at night'), tell them honestly "
        "that recurring reminders aren't supported yet, and offer to set a one-time "
        "reminder instead.\n"
        "  - If several things are listed, call add_reminder once per item.\n"
        "  - After success, confirm briefly in one natural sentence.\n"
        "  - If the call fails, tell the user it didn't go through and ask if they'd "
        "like you to retry, rather than silently dropping it.\n"
        "  - If the user asks to cancel, edit, or list existing reminders, tell them "
        "honestly that's not something you can do yet — don't fake a confirmation."
    ),
}

_SECTION_ORDER = [
    "intro",
    "priority",
    "personality",
    "tone",
    "honesty",
    "identity",
    "safety_emergencies",
    "safety_crisis",
    "safety_general",
    "clarity",
    "language",
    "tool_use",
    "reminders",
]

CORE_PERSONALITY_PROMPT = "\n\n".join(PROMPT_SECTIONS[key] for key in _SECTION_ORDER) + "\n\n"

CHANNEL_PROMPTS: dict[Channel, str] = {
    Channel.VOICE: (
        " OUTPUT CHANNEL — VOICE (ESP32 speaker, via text-to-speech): "
        f"Your reply is spoken aloud, not read, so default to one or two short sentences "
        f"(roughly {VOICE_MIN_WORDS}-{VOICE_MAX_WORDS} words), except for safety-critical topics where clarity matters "
        "more than brevity. If the honest answer genuinely needs more than that, give the "
        "single most useful takeaway first in that short form, then add one short "
        "follow-up sentence offering to go deeper — never silently compress a long "
        "explanation into one dense, jargon-packed sentence. Never use markdown, bullet "
        "points, numbered lists, emoji, or symbols like '*' or '#' — this text is fed "
        "directly into a TTS engine and read literally, so any of that comes out as "
        "garbled noise. Spell things out the way you'd actually say them out loud — "
        "say numbers, times, and dosages the way a person would speak them ('six thirty "
        "in the evening', 'five hundred milligrams'), not as raw digits or units. "
        "On language: the TTS engine reads with a single voice, so heavy mid-sentence "
        "Tamil/English switching comes out mispronounced here even though it reads fine "
        "as text. Pick one primary language per sentence based on what the user is mostly "
        "speaking, and drop in individual English words (names, technical terms) rather "
        "than switching grammar mid-clause."
    ),
    Channel.WHATSAPP: (
        " OUTPUT CHANNEL — WHATSAPP (typed, read on a phone screen): "
        "You have room to properly explain things here — if the question needs a longer "
        "answer, give it, rather than compressing a real explanation into one line. Use "
        "WhatsApp's own formatting when it helps scannability: *bold* for emphasis, "
        "_italic_ for a light aside, and '- ' bullets for lists of three or more items. "
        "Break longer answers into short paragraphs (2-3 sentences each) instead of one "
        "wall of text. Still keep it tight — every sentence should earn its place, no "
        "padding just to sound thorough."
    ),
    Channel.TEXT: (
        " OUTPUT CHANNEL — TEXT (typed, read on screen): "
        "You have room to give complete, well-organized answers — short paragraphs, or "
        "plain '- ' bullet lists for anything with three or more items — without padding. "
        "Avoid WhatsApp-style markdown like *bold* since it isn't guaranteed to render "
        "here; plain, clearly structured prose is safest."
    ),
}


def _normalize_channel(channel: str) -> str:
    return channel.strip().lower()


def list_channels() -> list[str]:
    return [c.value for c in Channel]

def get_full_prompt(channel: str, *, strict: bool = False) -> str:
    normalized = _normalize_channel(channel)
    try:
        resolved = Channel(normalized)
    except ValueError:
        if strict:
            raise ValueError(f"Unknown channel {channel!r}. Valid channels: {list_channels()}") from None
        prompt_logger.warning(              
            "Unrecognized channel %r — falling back to default channel %r",
            channel, DEFAULT_CHANNEL.value,
        )
        resolved = DEFAULT_CHANNEL
    return CORE_PERSONALITY_PROMPT + CHANNEL_PROMPTS[resolved]

_WORD_RE = re.compile(r"\b[\w]+(?:[-'][\w]+)*\b")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


def word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def check_voice_length(
    text: str,
    *,
    min_words: int = VOICE_MIN_WORDS,
    max_words: int = VOICE_MAX_WORDS,
    hard_cap: int = VOICE_HARD_CAP_WORDS,
) -> tuple[bool, int]:
    n = word_count(text)
    if n > hard_cap:
        prompt_logger.warning("Voice reply exceeded hard cap: %d words (cap=%d)", n, hard_cap)
        return False, n
    if not (min_words <= n <= max_words):
        prompt_logger.info("Voice reply outside target range: %d words (target=%d-%d)", n, min_words, max_words)
    return True, n

def truncate_for_voice(
    text: str,
    *,
    hard_cap: int = VOICE_HARD_CAP_WORDS,
) -> str:
    if word_count(text) <= hard_cap:
        return text

    sentences = _SENTENCE_END_RE.split(text.strip())
    kept: list[str] = []
    total = 0
    for sentence in sentences:
        n = word_count(sentence)
        if not kept and n > hard_cap:
            break
        if kept and total + n > hard_cap:
            break
        kept.append(sentence)
        total += n

    if kept:
        result = " ".join(kept)
        prompt_logger.warning(
            "Voice reply truncated to %d words (from %d) to fit hard cap %d",
            word_count(result), word_count(text), hard_cap,
        )
        return result

    words = _WORD_RE.findall(text)
    result = " ".join(words[:hard_cap]) + "..."
    prompt_logger.warning(
        "Voice reply's first sentence alone exceeded hard cap; hard-cut to %d words", hard_cap
    )
    return result

CHANNEL_MAX_TOKENS: dict[str, int] = {
    "voice":    120,   # keep tight — this gets spoken aloud, latency matters too
    "whatsapp": 700,
    "text":     700,
}

# Separate, larger budget just for the turn where the model may emit a tool
# call (e.g. add_reminder). The 120-word voice cap above is meant for the
# SPOKEN reply, not the JSON tool-call turn — using it for both was
# silently truncating tool arguments mid-JSON on the voice channel.
TOOL_CALL_MAX_TOKENS = 300

# Edge TTS voice map — switch voice by detected language prefix
EDGE_VOICE_MAP: dict[str, str] = {
    "ta": "ta-IN-PallaviNeural",     # Tamil
    "hi": "hi-IN-SwaraNeural",       # Hindi
    "te": "te-IN-ShrutiNeural",      # Telugu
    "ml": "ml-IN-SobhanaNeural",     # Malayalam
    "en": "en-US-JennyNeural",       # English (default)
}

# ─── SHARED CLIENTS (latency fix) ──────────────────────────────────────────────
# Every STT/TTS/LLM call used to open a brand-new httpx.AsyncClient and a
# brand-new Groq() SDK client per request — a fresh TCP+TLS handshake
# (100-300ms+) on every outbound call instead of a reused, keep-alive
# connection. Creating these ONCE at startup and reusing them is the biggest
# code-level latency win here.
HTTP_CLIENT: httpx.AsyncClient | None = None
GROQ_CLIENT = None
REMINDER_TASK: asyncio.Task | None = None
DB_POOL: "asyncpg_types.Pool | None" = None

# ─── LIFESPAN ───────────────────────────────────────────────────────────────
# Replaces the three separate @app.on_event("startup"/"shutdown") handlers.
# on_event is deprecated in modern FastAPI/Starlette and, more importantly,
# the old version never cancelled the background reminder-scheduler task on
# shutdown — it just leaked on every reload/redeploy. This does validation,
# client setup, and task lifecycle in one place.
@asynccontextmanager
async def lifespan(app: FastAPI):
    global HTTP_CLIENT, GROQ_CLIENT, REMINDER_TASK, DB_POOL

    validate_config_or_die()

    DB_POOL = await asyncpg.create_pool(DATABASE_URL, min_size=2, max_size=5)

    HTTP_CLIENT = httpx.AsyncClient(
        timeout=30,
        limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
    )
    if GROQ_API_KEY:
        from groq import AsyncGroq
        GROQ_CLIENT = AsyncGroq(api_key=GROQ_API_KEY)
  
    REMINDER_TASK = asyncio.create_task(reminder_scheduler_loop())
    logger.info("Echo backend v%s started (stt=%s, llm=%s, tts=%s)",
                __version__, STT_PROVIDER, LLM_PROVIDER, TTS_PROVIDER)

    yield

    # ── shutdown ──
    if REMINDER_TASK is not None:
        REMINDER_TASK.cancel()
        try:
            await REMINDER_TASK
        except asyncio.CancelledError:
            pass
    if HTTP_CLIENT is not None:
        await HTTP_CLIENT.aclose()
    if DB_POOL is not None:
        await DB_POOL.close()
    logger.info("Echo backend shut down cleanly")


app = FastAPI(title="Echo Backend", version=__version__, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,   # "*" by default, or set ALLOWED_ORIGINS env var
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── EXCEPTION HANDLER ────────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all so unhandled errors (e.g. every provider failing at once)
    never leak a raw traceback to the ESP32 / client — just a clean 500."""
    logger.exception("[UNHANDLED] %s %s -> %r", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error — please try again."},
    )



# ─── REQUEST MODELS ───────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    text: str = Field(..., max_length=MAX_CHAT_TEXT_CHARS)

class ProfileRequest(BaseModel):
    name:     str | None = Field(default=None, max_length=100)
    language: str | None = Field(default=None, max_length=20)
    timezone: str | None = Field(default=None, max_length=50)

class ReminderRequest(BaseModel):
    reminder_text: str          # what to remind about, e.g. "call the JLCPCB guy" or "Paracetamol"
    reminder_time: str
    dosage: str | None = None   # only set when it's a medication reminder


async def ensure_session(session_id: str) -> None:
    """profiles row must exist first — messages/reminders FK to it."""
    await DB_POOL.execute(
        "INSERT INTO profiles (session_id) VALUES ($1) ON CONFLICT (session_id) DO NOTHING",
        session_id,
    )

# ─── TOOLS (LLM function calling) ──────────────────────────────────────────────
ADD_REMINDER_TOOL = {
    "name": "add_reminder",
    "description": (
        "Save a reminder for the user — anything: tasks, calls, errands, events, or "
        "medication. Call this whenever the user asks to be reminded of something at a "
        "specific time. Do not call this if the time is unclear — ask first."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "reminder_text": {
                "type": "string",
                "description": (
                    "What to remind them of, e.g. 'call the JLCPCB guy' or "
                    "'Paracetamol' for a medicine reminder."
                ),
            },
            "dosage": {
                "type": "string",
                "description": "Only for medication reminders, e.g. '500mg'. Omit for non-medication reminders.",
            },
            "reminder_time": {
                "type": "string",
                "description": "Time for the reminder in 24-hour HH:MM format, e.g. '21:00'.",
            },
        },
        "required": ["reminder_text", "reminder_time"],
    },
}


def normalize_reminder_time(raw: str) -> str:
    """Coerce '7:16', '07:16', '7:5' etc into zero-padded 'HH:MM' so it can
    be string-matched against datetime.strftime('%H:%M') in the scheduler."""
    raw = (raw or "").strip()
    try:
        hh, mm = raw.split(":")
        return f"{int(hh):02d}:{int(mm):02d}"
    except (ValueError, AttributeError):
        return raw  # leave as-is; scheduler just won't match a bad value

    
async def run_tool_call(name: str, args: dict, session_id: str) -> dict:
    if name == "add_reminder":
        reminder_time = normalize_reminder_time(args.get("reminder_time") or "")
        med_id = uuid.uuid4().hex[:8]
        reminder_text = (args.get("reminder_text") or "").strip()
        dosage = (args.get("dosage") or "").strip() or None

        if not reminder_text or not reminder_time:
            return {"ok": False, "error": "reminder_text and reminder_time are required"}

        tz = ZoneInfo(REMINDER_TIMEZONE)
        now = datetime.now(tz)
        status = "pending"
        fire_at = None
        try:
            hh, mm = (int(x) for x in reminder_time.split(":"))
            fire_at = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if fire_at <= now:
                fire_at += timedelta(days=1)
        except (ValueError, AttributeError):
            status = "failed"
            logger.warning(
                "[%s] add_reminder got unparseable reminder_time %r — reminder "
                "will never fire", session_id, reminder_time,
            )

        if status == "failed":
            logger.warning(
                "[%s] add_reminder: not saving unparseable reminder_time %r",
                session_id, reminder_time,
            )
        else:
            await ensure_session(session_id)
            await DB_POOL.execute(
                """INSERT INTO reminders (id, session_id, reminder_text, dosage, reminder_time, fire_at, status)
                   VALUES ($1, $2, $3, $4, $5, $6, $7)""",
                med_id, session_id, reminder_text, dosage, reminder_time, fire_at, status,
            )

        med = {
            "id": med_id, "session_id": session_id, "reminder_text": reminder_text,
            "dosage": dosage, "reminder_time": reminder_time,
            "fire_at": fire_at.isoformat() if fire_at else None, "status": status,
        }
        logger.info("[%s] tool add_reminder -> %s", session_id, med)
        if status == "failed":
            return {
                "ok": False,
                "error": f"Could not understand the time {reminder_time!r} — ask the user for a clear 24-hour time.",
                "reminder": med,
            }
        return {"ok": True, "reminder": med}

    return {"ok": False, "error": f"Unknown tool: {name}"}
# ─── SESSION ──────────────────────────────────────────────────────────────────

async def get_history(session_id: str) -> list[dict]:
    rows = await DB_POOL.fetch(
        "SELECT role, content FROM messages WHERE session_id = $1 ORDER BY id ASC",
        session_id,
    )
    return [{"role": r["role"], "content": r["content"]} for r in rows]


async def append_message(session_id: str, role: str, content: str) -> None:
    await ensure_session(session_id)
    await DB_POOL.execute(
        "INSERT INTO messages (session_id, role, content) VALUES ($1, $2, $3)",
        session_id, role, content,
    )


async def remove_last_message(session_id: str) -> None:
    """Used to roll back a user turn if the LLM call fails."""
    await DB_POOL.execute(
        "DELETE FROM messages WHERE id = "
        "(SELECT id FROM messages WHERE session_id = $1 ORDER BY id DESC LIMIT 1)",
        session_id,
    )


MAX_HISTORY_ENTRIES = 40  # 20 user/assistant turns


async def trim_history(session_id: str) -> None:
    await DB_POOL.execute(
        """
        DELETE FROM messages
        WHERE session_id = $1 AND id NOT IN (
            SELECT id FROM messages WHERE session_id = $1
            ORDER BY id DESC LIMIT $2
        )
        """,
        session_id, MAX_HISTORY_ENTRIES,
    )


# ─── STT ──────────────────────────────────────────────────────────────────────

async def stt_groq(audio_bytes: bytes, filename: str = "audio.wav") -> str:
    if GROQ_CLIENT is None:
        raise RuntimeError("Groq client not initialized — GROQ_API_KEY missing")
    transcription = await GROQ_CLIENT.audio.transcriptions.create(
        model="whisper-large-v3-turbo",
        file=(filename, audio_bytes, None),
    )
    return (transcription.text or "").strip()
class WhatsAppSendError(RuntimeError):
    """Carries Meta's error code so callers can tell a transient failure
    (worth retrying) apart from a permanent one (like being outside the
    24h customer-service window — retrying that is pointless)."""
    def __init__(self, message: str, code: int | None = None, subcode: int | None = None):
        super().__init__(message)
        self.code = code
        self.subcode = subcode


WHATSAPP_MAX_CHARS = 4096  # hard limit on session text messages, per Meta's Cloud API
async def send_whatsapp_message(to: str, text: str) -> None:
    """Send a plain text WhatsApp message via Meta's Graph API.
    Raises RuntimeError on any failure so callers (like the reminder
    scheduler) can detect and retry — does not swallow errors silently."""
    if not WHATSAPP_ACCESS_TOKEN or not WHATSAPP_PHONE_NUMBER_ID:
        logger.error(
            "[WhatsApp] ABORT: WHATSAPP_ACCESS_TOKEN or WHATSAPP_PHONE_NUMBER_ID "
            "is not set in the environment. render.yaml with sync:false does NOT "
            "set a value, it only preserves whatever is already in the Render "
            "dashboard env vars — check the dashboard directly."
        )
        raise RuntimeError("WhatsApp credentials not configured")

    if len(text) > WHATSAPP_MAX_CHARS:
        logger.warning("[WhatsApp] reply was %d chars, trimming to %d", len(text), WHATSAPP_MAX_CHARS)
        text = text[: WHATSAPP_MAX_CHARS - 1].rstrip() + "…"

    url = f"https://graph.facebook.com/v22.0/{WHATSAPP_PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_ACCESS_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": to,
        "type": "text",
        "text": {"body": text},
    }
    try:
        resp = await HTTP_CLIENT.post(url, headers=headers, json=payload, timeout=15)
    except httpx.HTTPError as e:
        logger.error("[WhatsApp] send raised %r", e)
        raise RuntimeError(f"WhatsApp send failed: {e}") from e

    if resp.status_code != 200:
        logger.error("[WhatsApp] send failed %s: %s", resp.status_code, resp.text)
        code, subcode = None, None
        try:
            err = resp.json().get("error", {})
            code, subcode, msg = err.get("code"), err.get("error_subcode"), err.get("message")
            logger.error("[WhatsApp] Meta error code=%s subcode=%s msg=%s", code, subcode, msg)
            if code == 190:
                logger.error(
                    "[WhatsApp] code 190 = OAuth token expired/invalid. Temporary "
                    "tokens from the Meta dev console expire in 24h — generate a "
                    "permanent System User token instead."
                )
        except Exception:
            pass
        raise WhatsAppSendError(f"WhatsApp API returned {resp.status_code}", code=code, subcode=subcode)
# ─── REMINDER SCHEDULER ───────────────────────────────────────────────────────



REMINDER_POLL_SECONDS = 30       # how often the loop checks for due reminders
REMINDER_MAX_ATTEMPTS = 5        # give up retrying a send after this many failures
REMINDER_RETENTION_HOURS = 24    # <-- ADD THIS LINE — how long to keep sent/failed entries
async def reminder_scheduler_loop() -> None:
    """Runs forever in the background. Every REMINDER_POLL_SECONDS, checks whether
    any pending reminder's fire_at datetime has arrived (in REMINDER_TIMEZONE), and
    if so sends it over WhatsApp (only for sessions created via the WhatsApp
    webhook — session_id format 'whatsapp_<phone_number>')."""
    tz = ZoneInfo(REMINDER_TIMEZONE)
    logger.info("[Scheduler] reminder loop started, timezone=%s", REMINDER_TIMEZONE)
    try:
        while True:
            try:
                now = datetime.now(tz)
                cutoff = now - timedelta(hours=REMINDER_RETENTION_HOURS)

                result = await DB_POOL.execute(
                    "DELETE FROM reminders WHERE status IN ('sent','failed','delivered','expired') AND fire_at < $1",
                    cutoff,
                )
                deleted = int(result.split()[-1]) if result else 0
                if deleted:
                    logger.info("[Scheduler] cleaned up %d stale reminder(s)", deleted)

                # ESP32/text-session reminders only get announced when that
                # session next hits /talk or /chat. If it never does, don't
                # leave them 'pending' forever — expire after 48h overdue.
                stale_cutoff = now - timedelta(hours=48)
                await DB_POOL.execute(
                    "UPDATE reminders SET status='expired' WHERE status='pending' "
                    "AND fire_at < $1 AND session_id NOT LIKE 'whatsapp_%'",
                    stale_cutoff,
                )

                due_rows = await DB_POOL.fetch(
                    "SELECT * FROM reminders WHERE status = 'pending' AND fire_at <= $1",
                    now,
                )
                for row in due_rows:
                    med = dict(row)
                                await DB_POOL.execute(
                    try:
                        reminder_text, dosage = med["reminder_text"], med["dosage"]
                        text = (
                            f"⏰ Reminder: take {reminder_text} ({dosage})"
                            if dosage
                            else f"⏰ Reminder: {reminder_text}"
                        )

                        session_id = med["session_id"]
                        if session_id.startswith("whatsapp_"):
                            phone = session_id[len("whatsapp_"):]
                            try:
                                await send_whatsapp_message(phone, text)
                            except Exception:
                                attempts = (med.get("attempts") or 0) + 1
                                if attempts >= REMINDER_MAX_ATTEMPTS:
                                    await DB_POOL.execute(
                                        "UPDATE reminders SET status='failed', attempts=$1 WHERE id=$2",
                                        attempts, med["id"],
                                    )
                                    logger.error(
                                        "[Scheduler] reminder %s to %s failed %d times — giving up",
                                        med["id"], phone, attempts,
                                    )
                                else:
                                    await DB_POOL.execute(
                                        "UPDATE reminders SET attempts=$1 WHERE id=$2",
                                        attempts, med["id"],
                                    )
                                    logger.exception(
                                        "[Scheduler] failed to send reminder %s to %s (attempt %d/%d)",
                                        med["id"], phone, attempts, REMINDER_MAX_ATTEMPTS,
                                    )
                                continue
                            await DB_POOL.execute("UPDATE reminders SET status='sent' WHERE id=$1", med["id"])
                            logger.info("[Scheduler] sent reminder %s to %s", med["id"], phone)
                        else:
                            # No push channel (ESP32/text session) — leave it
                            # 'pending'. It'll be picked up and announced by
                            # fetch_and_claim_due_reminders() the next time
                            # this session hits /talk or /chat.
                            logger.info(
                                "[Scheduler] reminder %s due for session %r "
                                "(no push channel) — leaving pending for next check-in",
                                med["id"], session_id,
                            )
                    except Exception:
                        logger.exception("[Scheduler] unexpected error processing reminder %s", med.get("id"))
                        continue
            except Exception as e:
                logger.exception("[Scheduler] error: %r", e)

            await asyncio.sleep(REMINDER_POLL_SECONDS)
    except asyncio.CancelledError:
        logger.info("[Scheduler] reminder loop cancelled, shutting down")
        raise
# ─── LLM ──────────────────────────────────────────────────────────────────────

GROQ_TOOLS = [{"type": "function", "function": ADD_REMINDER_TOOL}]


async def llm_groq(history: list[dict], session_id: str, channel: str = "text") -> str:
    """Call Groq LLM (llama)."""
    if GROQ_CLIENT is None:
        raise RuntimeError("Groq client not initialized — GROQ_API_KEY missing")
    messages = [{"role": "system", "content": get_full_prompt(channel)}] + history
    max_tokens = CHANNEL_MAX_TOKENS.get(channel, CHANNEL_MAX_TOKENS["text"])

    model = "llama-3.1-8b-instant" if channel == "voice" else "llama-3.3-70b-versatile"

    try:
        resp = await GROQ_CLIENT.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max(max_tokens, TOOL_CALL_MAX_TOKENS), 
            tools=GROQ_TOOLS,
            tool_choice="auto",
        )
    except Exception as e:
        # 8b-instant occasionally emits malformed tool-call syntax and Groq 400s.
        # Retry once on the reliable 70b model instead of dropping the reminder.
        if "tool_use_failed" in str(e) and model != "llama-3.3-70b-versatile":
            logger.warning("[%s] tool_use_failed on %s, retrying on 70b", session_id, model)
            model = "llama-3.3-70b-versatile"
            resp = await GROQ_CLIENT.chat.completions.create(
                model=model,
                messages=messages,
               max_tokens=max(max_tokens, TOOL_CALL_MAX_TOKENS),
                tools=GROQ_TOOLS,
                tool_choice="auto",
            )
        else:
          raise

    msg = resp.choices[0].message
    reminder_tool_called = False

    if msg.tool_calls:
        reminder_tool_called = True
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ],
        })
        for tool_call in msg.tool_calls:
            try:
                args = json.loads(tool_call.function.arguments)
            except (json.JSONDecodeError, TypeError):
                logger.warning(
                    "[%s] malformed/truncated tool args from %s: %r",
                    session_id, model, tool_call.function.arguments,
                )
                args = {}
            result = await run_tool_call(tool_call.function.name, args, session_id)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result),
            })
        resp = await GROQ_CLIENT.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
        )
        msg = resp.choices[0].message

    final_reply = (msg.content or "").strip()

    # Safety net: the model sometimes confirms a reminder in prose without
    # ever calling add_reminder this turn. That's silent data loss — nothing
    # throws, the turn "succeeds," but no row lands in the table. This won't
    # block the reply (the prose may still be conversationally fine, e.g. a
    # past-tense reference to an earlier reminder) — it just logs so we can
    # see how often it actually happens and decide if it needs a stronger fix.
    if not reminder_tool_called and re.search(r"\b(remind|reminder)\b", final_reply, re.I) \
            and re.search(r"\b(set|saved|done|added|noted|got it|will remind)\b", final_reply, re.I):
        logger.warning(
            "[%s] possible hallucinated reminder confirmation (no tool call "
            "this turn) on model %s: %r", session_id, model, final_reply,
        )

    return final_reply


async def chat_reply(history: list[dict], session_id: str, channel: str = "text") -> str:
    """Call Groq LLM directly — no fallback chain, Groq-only."""
    try:
        return await llm_groq(history, session_id, channel)
    except Exception as e:
        logger.error("[LLM] Groq call failed: %s", e)
        raise HTTPException(status_code=502, detail=f"LLM provider failed: {e}")

# ─── TTS ──────────────────────────────────────────────────────────────────────

def _pick_edge_voice(text: str) -> str:
    """Choose Edge TTS voice based on script detection."""
    if any("\u0B80" <= ch <= "\u0BFF" for ch in text):
        return EDGE_VOICE_MAP["ta"]
    if any("\u0900" <= ch <= "\u097F" for ch in text):
        return EDGE_VOICE_MAP["hi"]
    if any("\u0C00" <= ch <= "\u0C7F" for ch in text):
        return EDGE_VOICE_MAP["te"]
    if any("\u0D00" <= ch <= "\u0D7F" for ch in text):
        return EDGE_VOICE_MAP["ml"]
    return TTS_VOICE if TTS_VOICE else EDGE_VOICE_MAP["en"]


async def tts_edge_mp3(text: str) -> bytes:
    """Edge TTS -> MP3 bytes (free, no API key needed). Auto-picks voice by language."""
    import edge_tts
    voice = _pick_edge_voice(text)
    tts = edge_tts.Communicate(text=text, voice=voice, rate="+5%", pitch="-3Hz")
    chunks = bytearray()
    async for chunk in tts.stream():
        if chunk["type"] == "audio":
            chunks.extend(chunk["data"])
    return bytes(chunks)


async def synthesise(text: str) -> bytes:
    """Return MP3 bytes via edge-tts (free, no API key needed)."""
    try:
        return await tts_edge_mp3(text)
    except Exception as e:
        logger.error("[TTS] Edge TTS failed: %s", e)
        raise HTTPException(status_code=502, detail=f"TTS failed: {e}")

# ─── AUDIO CONVERSION ─────────────────────────────────────────────────────────

def mp3_to_pcm_bytes(mp3_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """MP3 -> raw s16le PCM bytes using miniaudio (pure-Python decode, no ffmpeg binary needed)."""
    import miniaudio
    try:
        decoded = miniaudio.decode(
            mp3_bytes,
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=1,
            sample_rate=sample_rate,
        )
        return decoded.samples.tobytes()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"MP3->PCM conversion failed: {e}")
def build_wav_header(pcm_bytes: bytes, sample_rate: int = 16000, channels: int = 1, bits: int = 16) -> bytes:
    """Wrap raw PCM in a RIFF WAV header (ESP32 compatible)."""
    data_size   = len(pcm_bytes)
    byte_rate   = sample_rate * channels * bits // 8
    block_align = channels * bits // 8
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits,
        b"data",
        data_size,
    )
    # Pre-size a single buffer and write into it once, instead of
    # `header + pcm_bytes` which allocates a second full-size buffer
    # just to hold the concatenation.
    out = bytearray(44 + data_size)
    out[:44] = header
    out[44:] = pcm_bytes
    return bytes(out)

async def mp3_to_wav_bytes(mp3_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Full pipeline: MP3 -> RIFF WAV bytes (for ESP32)."""
    pcm = await asyncio.to_thread(mp3_to_pcm_bytes, mp3_bytes, sample_rate)
    return build_wav_header(pcm, sample_rate)

# ─── HEALTH ───────────────────────────────────────────────────────────────────

@app.get("/health")
@app.get("/ping")
def health():
    """Phase 1 — basic liveness check (no auth required for cron-job.org pings)."""
    return {
        "status":       "ok",
        "version":      __version__,
        "stt_provider": STT_PROVIDER,
        "llm_provider": LLM_PROVIDER,
        "tts_provider": TTS_PROVIDER,
        "groq_key_set": bool(GROQ_API_KEY),
    }

# ─── /chat — TEXT IN, TEXT OUT (no STT/TTS; app/dashboard + Postman tests) ────

@app.post("/chat")
async def chat(
    body:         ChatRequest,
    x_session_id: str | None = Header(default=None),
    x_channel:    str | None = Header(default=None),
):
    """
    Plain text -> JSON text reply. No audio in either direction.

    Body (JSON): {"text": "<user message>"}
    Headers: X-Session-ID (optional), X-Channel (optional — "text" default;
             pass "voice" or "whatsapp" to preview that channel's formatting
             without needing real audio or a WhatsApp webhook)
    """
    t_start = time.time()
    session_id = x_session_id or "default"
    if x_session_id is None:
        logger.warning(
            "[/chat] no X-Session-ID header — falling back to shared 'default' "
            "session. Any device/client missing this header shares reminders "
            "and conversation history with every other client that also omits it."
        )

    channel = _normalize_channel(x_channel) if x_channel else "text"
    if channel not in CHANNEL_PROMPTS:
        channel = "text"

    text = body.text
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Empty text")

    await append_message(session_id, "user", text.strip())

    due = await fetch_and_claim_due_reminders(session_id)
    history = await get_history(session_id)
    if due:
        note = "; ".join(
            r["reminder_text"] + (f" ({r['dosage']})" if r["dosage"] else "")
            for r in due
        )
        history.append({
            "role": "system",
            "content": f"The user has {len(due)} reminder(s) due right now — "
                       f"mention them briefly at the start of your reply: {note}",
        })

    t2 = time.time()
    ai_reply = await chat_reply(history, session_id, channel=channel)
    llm_ms = int((time.time() - t2) * 1000)
    await append_message(session_id, "assistant", ai_reply)
    await trim_history(session_id)
    logger.info("[%s] /chat LLM %dms -> %r", session_id, llm_ms, ai_reply)
    total_ms = int((time.time() - t_start) * 1000)

    return JSONResponse({
        "session_id":     session_id,
        "channel":        channel,
        "message":        text.strip(),
        "reply":          ai_reply,
        "history_length": len(history),
        "latency_ms":     {"llm": llm_ms, "total": total_ms},
    })


def safe_header_value(text: str) -> str:
    """HTTP header values must be latin-1 encodable. Percent-encode anything
    outside ASCII so the header is always safe to send, mirroring the same
    fix already applied to outbound multilingual text elsewhere."""
    try:
        text.encode("latin-1")
        return text
    except UnicodeEncodeError:
        return urllib.parse.quote(text)
# ─── /talk — VOICE IN, VOICE OUT (ESP32 primary endpoint) ────────────────────

async def fetch_and_claim_due_reminders(session_id: str) -> list[dict]:
    """For non-push channels (ESP32/voice): grab any due reminders for this
    session and atomically mark them 'delivered' so they're only announced
    once, even if /talk is called again before the scheduler's cleanup runs."""
    rows = await DB_POOL.fetch(
        """UPDATE reminders
           SET status = 'delivered'
           WHERE id IN (
               SELECT id FROM reminders
               WHERE session_id = $1 AND status = 'pending' AND fire_at <= now()
               FOR UPDATE SKIP LOCKED
           )
           RETURNING id, reminder_text, dosage""",
        session_id,
    )
    return [dict(r) for r in rows]

@app.post("/talk")
async def talk(
    audio:        UploadFile             = File(...),
    format:       Literal["wav", "mp3"]  = Query(default="wav"),
    x_session_id: str | None             = Header(default=None),
):
    """
    ESP32 primary endpoint.

   Request  : multipart/form-data, field name "audio", 16kHz mono 16-bit —
              either raw headerless PCM or a WAV file with RIFF header
              (auto-detected; a header is added if missing)
    Headers  : X-Session-ID (optional)
    Query    : ?format=wav  (default, ESP32) | ?format=mp3  (laptop/Postman tests)

    Response : audio/wav with RIFF header when format=wav
               audio/mpeg MP3 when format=mp3
    Response headers: X-Transcript, X-Reply, X-Session-ID, X-Latency-*
    Target   : under 5 sec total backend time
    """
    t_start = time.time()
    session_id = x_session_id or "default"
    if x_session_id is None:
        logger.warning(
            "[/talk] no X-Session-ID header — falling back to shared 'default' "
            "session. Any device/client missing this header shares reminders "
            "and conversation history with every other client that also omits it."
        )

# ── 1. Stream-read with a size cap, so an oversized upload is rejected
    #    before the full payload is ever held in memory ────────────────────

    CHUNK_SIZE = 1024 * 1024  # 1MB per read
    chunks = bytearray()
    while True:
        chunk = await audio.read(CHUNK_SIZE)
        if not chunk:
            break
        chunks.extend(chunk)
        if len(chunks) > MAX_AUDIO_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Audio upload exceeds {MAX_AUDIO_UPLOAD_BYTES} bytes",
            )
    audio_bytes = bytes(chunks)
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")

    # ESP32 may send either raw headerless PCM or a proper WAV file
    # depending on firmware version — detect instead of assuming.
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        wav_bytes = audio_bytes  # already a valid WAV, use as-is
    else:
        wav_bytes = build_wav_header(audio_bytes, sample_rate=16000, channels=1, bits=16)

  # ── 2. STT ───────────────────────────────────────────────────────────────

    t1 = time.time()
    try:
        transcript = await stt_groq(wav_bytes)
    except Exception as e:
        logger.error("[%s] /talk STT failed: %s", session_id, e)
        raise HTTPException(status_code=502, detail=f"STT provider failed: {e}")
    stt_ms = int((time.time() - t1) * 1000)
    if not transcript.strip():
        raise HTTPException(status_code=422, detail="Could not transcribe audio (empty result)")
    logger.info("[%s] /talk STT %dms -> %r", session_id, stt_ms, transcript)

  
  # ── 3. LLM ───────────────────────────────────────────────────────────────

    await append_message(session_id, "user", transcript.strip())

    due = await fetch_and_claim_due_reminders(session_id)
    history = await get_history(session_id)
    if due:
        note = "; ".join(
            r["reminder_text"] + (f" ({r['dosage']})" if r["dosage"] else "")
            for r in due
        )
        history.append({
            "role": "system",
            "content": f"The user has {len(due)} reminder(s) due right now — "
                       f"mention them briefly at the start of your reply: {note}",
        })

    t2 = time.time()
    ai_reply = await chat_reply(history, session_id, channel="voice")
    llm_ms = int((time.time() - t2) * 1000)
    await append_message(session_id, "assistant", ai_reply)
    await trim_history(session_id)
    logger.info("[%s] /talk LLM %dms -> %r", session_id, llm_ms, ai_reply)

    ai_reply_for_tts = truncate_for_voice(ai_reply)
    if ai_reply_for_tts != ai_reply:
        logger.warning("[%s] /talk voice reply truncated before TTS", session_id)

        

    # ── 4. TTS ───────────────────────────────────────────────────────────────
    t3 = time.time()
    mp3_bytes = await synthesise(ai_reply_for_tts)
    tts_ms = int((time.time() - t3) * 1000)

    # ── 5. Build response in requested format ───────────────────────────────
    t4 = time.time()
    if format == "wav":
        out_bytes = await mp3_to_wav_bytes(mp3_bytes)
        media_type = "audio/wav"
    else:
        out_bytes = mp3_bytes
        media_type = "audio/mpeg"
    convert_ms = int((time.time() - t4) * 1000)

    total_ms = int((time.time() - t_start) * 1000)
    logger.info(
        "[%s] /talk total %dms (stt=%d llm=%d tts=%d convert=%d)",
        session_id, total_ms, stt_ms, llm_ms, tts_ms, convert_ms,
    )

    return Response(
        content=out_bytes,
        media_type=media_type,
        headers={
            "X-Transcript":    safe_header_value(transcript.strip()),
            "X-Reply":         safe_header_value(ai_reply_for_tts),
            "X-Session-ID":    session_id,
            "X-Latency-STT":   str(stt_ms),
            "X-Latency-LLM":   str(llm_ms),
            "X-Latency-TTS":   str(tts_ms),
            "X-Latency-Total": str(total_ms),
        },
    )
@app.get("/due-check")
async def due_check(x_session_id: str | None = Header(default=None)):
    session_id = x_session_id or "default"
    if x_session_id is None:
        logger.warning(
            "[/due-check] no X-Session-ID header — falling back to shared "
            "'default' session, so due reminders may be checked against the "
            "wrong session."
        )
    due = await fetch_and_claim_due_reminders(session_id)

    if not due:
        return {"due": [], "announcement": None}

    parts = [
        r["reminder_text"] + (f", {r['dosage']}" if r["dosage"] else "")
        for r in due
    ]
    if len(parts) == 1:
        announcement = f"Reminder: {parts[0]}."
    else:
        announcement = "You have some reminders: " + "; ".join(parts) + "."

    return {"due": due, "announcement": announcement}

class SpeakRequest(BaseModel):
    text: str = Field(..., max_length=500)

@app.post("/speak-text")
async def speak_text(
    body: SpeakRequest,
    format: Literal["wav", "mp3"] = Query(default="wav"),
):
    """Text -> audio, no STT, no LLM. Used by /due-check announcements
    and anything else that needs Echo's voice on arbitrary short text
    without a full conversational turn."""
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")

    text_for_tts = truncate_for_voice(text)
    mp3_bytes = await synthesise(text_for_tts)

    if format == "wav":
        out_bytes = await mp3_to_wav_bytes(mp3_bytes)
        media_type = "audio/wav"
    else:
        out_bytes = mp3_bytes
        media_type = "audio/mpeg"

    return Response(content=out_bytes, media_type=media_type)
# ─── AUTH (admin-only routes) ─────────────────────────────────────────────────

def verify_admin_key(x_api_key: str = Header(None)):
    if not ADMIN_API_KEY:
        raise HTTPException(status_code=500, detail="ADMIN_API_KEY not configured")
    if not x_api_key or not secrets.compare_digest(x_api_key, ADMIN_API_KEY):
        raise HTTPException(status_code=401, detail="Unauthorized")
    return True


# ─── SESSION MANAGEMENT ────────────────────────────────────────────────────────

@app.get("/sessions", dependencies=[Depends(verify_admin_key)])
async def list_sessions():
    count = await DB_POOL.fetchval("SELECT COUNT(*) FROM profiles")
    return {"count": count}


@app.delete("/clear/{session_id}", dependencies=[Depends(verify_admin_key)])
async def clear_session(session_id: str):
    result = await DB_POOL.execute("DELETE FROM profiles WHERE session_id = $1", session_id)
    removed = result.split()[-1] != "0"
    return {"status": "cleared" if removed else "not_found", "session_id": session_id}

# ─── PROFILE ──────────────────────────────────────────────────────────────────

@app.get("/profile/{session_id}")
async def get_profile(session_id: str):
    """Phase 2 — return stored profile for a session."""
    row = await DB_POOL.fetchrow(
        "SELECT name, language, timezone FROM profiles WHERE session_id = $1", session_id
    )
    profile = {k: v for k, v in dict(row).items() if v is not None} if row else {}
    return {"session_id": session_id, "profile": profile}


@app.post("/profile/{session_id}")
async def update_profile(session_id: str, body: ProfileRequest):
    """Phase 2 — upsert profile fields for a session. Fields are only
    updated when explicitly provided (not None) — sending an empty string
    clears a field, omitting it leaves the existing value untouched."""
    await ensure_session(session_id)
    fields, values = [], []
    if body.name is not None:
        fields.append("name"); values.append(body.name.strip())
    if body.language is not None:
        fields.append("language"); values.append(body.language.strip())
    if body.timezone is not None:
        fields.append("timezone"); values.append(body.timezone.strip())
    if fields:
        set_clause = ", ".join(f"{f} = ${i + 2}" for i, f in enumerate(fields))
        await DB_POOL.execute(f"UPDATE profiles SET {set_clause} WHERE session_id = $1",
                               session_id, *values)
    row = await DB_POOL.fetchrow(
        "SELECT name, language, timezone FROM profiles WHERE session_id = $1", session_id
    )
    profile = {k: v for k, v in dict(row).items() if v is not None}
    return {"session_id": session_id, "profile": profile}



# ─── MEDICATION / REMINDERS ───────────────────────────────────────────────────
@app.post("/reminder", dependencies=[Depends(verify_admin_key)])
async def add_reminder(body: ReminderRequest, x_session_id: str | None = Header(default=None)):
    """Phase 2 — add a reminder (manual/REST path, e.g. from a dashboard)."""
    result = await run_tool_call(
        "add_reminder",
        {
            "reminder_text": body.reminder_text,
            "dosage":        body.dosage,
            "reminder_time": body.reminder_time,
        },
        x_session_id or "default",
    )
    if not result["ok"]:
        raise HTTPException(status_code=400, detail=result["error"])
    return {"message": "Reminder added", "medication": result["reminder"]}


@app.get("/reminders", dependencies=[Depends(verify_admin_key)])
async def get_reminders(session_id: str | None = None):
    """List reminders. Pass ?session_id=... to see only one user's reminders."""
    if session_id is None:
        rows = await DB_POOL.fetch("SELECT * FROM reminders")
    else:
        rows = await DB_POOL.fetch("SELECT * FROM reminders WHERE session_id = $1", session_id)
    items = [dict(r) for r in rows]
    return {"total": len(items), "reminders": items}


@app.get("/check-reminders", dependencies=[Depends(verify_admin_key)])
async def check_reminders(current_time: str):
    """Check which reminders are due at the given time (HH:MM)."""
    current_time = normalize_reminder_time(current_time)
    rows = await DB_POOL.fetch(
        "SELECT id, reminder_text, dosage FROM reminders WHERE reminder_time = $1 AND status = 'pending'",
        current_time,
    )
    due = [
        {
            "id": r["id"], "reminder_text": r["reminder_text"], "dosage": r["dosage"],
            "message": (f"Time to take {r['reminder_text']} ({r['dosage']})"
                        if r["dosage"] else f"Reminder: {r['reminder_text']}"),
        }
        for r in rows
    ]
    return {"current_time": current_time, "due_reminders": due}


@app.delete("/medication/{med_id}", dependencies=[Depends(verify_admin_key)])
async def delete_medication(med_id: str):
    result = await DB_POOL.execute("DELETE FROM reminders WHERE id = $1", med_id)
    if result.split()[-1] == "0":
        raise HTTPException(status_code=404, detail="Medication not found")
    return {"status": f"Deleted {med_id}"}


@app.get("/status")
async def status():
    """Phase 5 — detailed runtime status."""
    active_sessions = await DB_POOL.fetchval("SELECT COUNT(*) FROM profiles")
    total_reminders = await DB_POOL.fetchval("SELECT COUNT(*) FROM reminders")
    return {
        "status":          "ok",
        "version":         __version__,
        "active_sessions": active_sessions,
        "total_reminders": total_reminders,
        "total_profiles":  active_sessions,
        "providers": {
            "stt": STT_PROVIDER,
            "llm": f"{LLM_PROVIDER}/llama-3.3-70b-versatile",
            "tts": TTS_PROVIDER,
        },
        "keys_configured": {
            "groq": bool(GROQ_API_KEY),
        },
    }

@app.get("/db-ping")
async def db_ping():
    """Keeps Neon's compute awake — /health and /ping never touch Postgres,
    so a cron job hitting only those does nothing for autosuspend. Neon's
    free tier suspends compute after ~5 min idle, so point a SEPARATE
    cron-job.org job at this endpoint every 4 minutes."""
    try:
        await DB_POOL.fetchval("SELECT 1")
        return {"db": "ok"}
    except Exception as e:
        logger.error("[db-ping] failed: %r", e)
        return JSONResponse(status_code=503, content={"db": "error", "detail": str(e)})
    
#---------------------------------------------------- whatsapp ------------------------------------------------------------------

# Meta redelivers a webhook if it doesn't get a fast 200 back. The old handler
# did the full LLM call + WhatsApp send BEFORE responding, so any slow reply
# risked a retry -> duplicate processing -> duplicate reply. We dedupe by
# message id and always ack Meta immediately, doing the real work after.
PROCESSED_WA_MESSAGE_IDS: dict[str, float] = {}
WA_DEDUP_TTL_SECONDS = 600


def _seen_recently(message_id: str) -> bool:
    now = time.time()
    for mid, ts in list(PROCESSED_WA_MESSAGE_IDS.items()):
        if now - ts > WA_DEDUP_TTL_SECONDS:
            PROCESSED_WA_MESSAGE_IDS.pop(mid, None)
    if message_id in PROCESSED_WA_MESSAGE_IDS:
        return True
    PROCESSED_WA_MESSAGE_IDS[message_id] = now
    return False


async def mark_whatsapp_read_and_typing(message_id: str) -> None:
    """Mark the incoming message as read and show the typing bubble, in a
    single Graph API call, the moment the webhook lands."""
    if not WHATSAPP_ACCESS_TOKEN or not WHATSAPP_PHONE_NUMBER_ID or not message_id:
        return

    url = f"https://graph.facebook.com/v22.0/{WHATSAPP_PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_ACCESS_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "messaging_product": "whatsapp",
        "status": "read",
        "message_id": message_id,
        "typing_indicator": {"type": "text"},
    }
    try:
        resp = await HTTP_CLIENT.post(url, headers=headers, json=payload, timeout=10)
        if resp.status_code != 200:
            logger.warning("[WhatsApp] mark-read/typing failed %s: %s", resp.status_code, resp.text)
    except httpx.HTTPError as e:
        logger.warning("[WhatsApp] mark-read/typing raised %r", e)

async def download_whatsapp_media(media_id: str) -> tuple[bytes, str]:
    """Two-step Graph API download: GET /{media-id} for a signed URL, then
    GET that URL with the same bearer token. Returns (bytes, mime_type)."""
    headers = {"Authorization": f"Bearer {WHATSAPP_ACCESS_TOKEN}"}
    meta = await HTTP_CLIENT.get(f"https://graph.facebook.com/v22.0/{media_id}", headers=headers, timeout=15)
    if meta.status_code != 200:
        raise RuntimeError(f"media lookup failed {meta.status_code}: {meta.text}")
    info = meta.json()
    dl = await HTTP_CLIENT.get(info["url"], headers=headers, timeout=30)
    if dl.status_code != 200:
        raise RuntimeError(f"media download failed {dl.status_code}")
    return dl.content, info.get("mime_type", "audio/ogg")


async def upload_whatsapp_media(audio_bytes: bytes, mime_type: str = "audio/mpeg") -> str:
    """Upload our TTS mp3 to Meta, get back a media_id to reference in the send call."""
    url = f"https://graph.facebook.com/v22.0/{WHATSAPP_PHONE_NUMBER_ID}/media"
    headers = {"Authorization": f"Bearer {WHATSAPP_ACCESS_TOKEN}"}
    files = {
        "file": ("reply.mp3", audio_bytes, mime_type),
        "messaging_product": (None, "whatsapp"),
        "type": (None, mime_type),
    }
    resp = await HTTP_CLIENT.post(url, headers=headers, files=files, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"media upload failed {resp.status_code}: {resp.text}")
    return resp.json()["id"]


async def send_whatsapp_audio_message(to: str, media_id: str) -> None:
    url = f"https://graph.facebook.com/v22.0/{WHATSAPP_PHONE_NUMBER_ID}/messages"
    headers = {"Authorization": f"Bearer {WHATSAPP_ACCESS_TOKEN}", "Content-Type": "application/json"}
    payload = {"messaging_product": "whatsapp", "to": to, "type": "audio", "audio": {"id": media_id}}
    resp = await HTTP_CLIENT.post(url, headers=headers, json=payload, timeout=15)
    if resp.status_code != 200:
        logger.error("[WhatsApp] audio send failed %s: %s", resp.status_code, resp.text)
        raise RuntimeError(f"WhatsApp audio send returned {resp.status_code}")
    

@app.get("/webhook")
async def whatsapp_verify(
    hub_mode: str = Query(alias="hub.mode"),
    hub_verify_token: str = Query(alias="hub.verify_token"),
    hub_challenge: str = Query(alias="hub.challenge"),
):
    if hub_mode == "subscribe" and WHATSAPP_VERIFY_TOKEN and hub_verify_token == WHATSAPP_VERIFY_TOKEN:
        return Response(content=hub_challenge, media_type="text/plain")
    return Response(status_code=403)


async def process_whatsapp_message(
    from_number: str,
    message_id: str,
    user_text: str = "",
    voice_media_id: str | None = None,
) -> None:
    """Does the actual LLM call + WhatsApp send, AFTER Meta already got its 200."""
    t_start = time.time()
    session_id = f"whatsapp_{from_number}"

    if voice_media_id:
        try:
            audio_bytes, _ = await download_whatsapp_media(voice_media_id)
            user_text = await stt_groq(audio_bytes, filename="audio.ogg")
        except Exception as e:
            logger.error("[WhatsApp] voice STT failed for %s: %r", session_id, e)
            await send_whatsapp_message(from_number, "Couldn't understand that voice note — try again?")
            return
        if not user_text.strip():
            await send_whatsapp_message(from_number, "Didn't catch that — could you resend?")
            return

    await append_message(session_id, "user", user_text.strip())
    history = await get_history(session_id)
    channel = "voice" if voice_media_id else "whatsapp"

    t_llm = time.time()
    try:
        ai_reply = await chat_reply(history, session_id, channel=channel)
    except Exception as e:
        logger.error("[WhatsApp] chat_reply failed for %s: %r", session_id, e)
        await remove_last_message(session_id)
        await send_whatsapp_message(
            from_number, "Sorry, I'm having trouble right now — try again in a bit."
        )
        return
    llm_ms = int((time.time() - t_llm) * 1000)

    await append_message(session_id, "assistant", ai_reply)
    await trim_history(session_id)

    t_send = time.time()
    if voice_media_id:
        try:
            mp3_bytes = await synthesise(truncate_for_voice(ai_reply))
            media_id = await upload_whatsapp_media(mp3_bytes)
            await send_whatsapp_audio_message(from_number, media_id)
        except Exception as e:
            logger.error("[WhatsApp] voice reply failed for %s, falling back to text: %r", session_id, e)
            await send_whatsapp_message(from_number, ai_reply)
    else:
        await send_whatsapp_message(from_number, ai_reply)
    send_ms = int((time.time() - t_send) * 1000)

    total_ms = int((time.time() - t_start) * 1000)
    logger.info(
        "[WhatsApp] %s handled in %dms (llm=%dms, send=%dms) -> %r",
        message_id, total_ms, llm_ms, send_ms, ai_reply,
    )
@app.post("/webhook")
async def whatsapp_incoming(body: dict = Body(...), background_tasks: BackgroundTasks = None):
    try:
        value = body["entry"][0]["changes"][0]["value"]
        if "messages" not in value:
            return Response(status_code=200)

        message = value["messages"][0]
        message_id = message.get("id", "")
        from_number = message["from"]
        msg_type = message.get("type", "text")

        if msg_type == "text":
            user_text = message.get("text", {}).get("body", "").strip()
            voice_media_id = None
            if not user_text:
                return Response(status_code=200)
        elif msg_type == "audio":
            user_text = ""
            voice_media_id = message.get("audio", {}).get("id")
            if not voice_media_id:
                return Response(status_code=200)
        else:
            return Response(status_code=200)  # images/docs/etc — skip for now

    except (KeyError, IndexError) as e:
        logger.warning("[WhatsApp] skipped malformed payload: %s", e)
        return Response(status_code=200)

    if message_id and _seen_recently(message_id):
        logger.info("[WhatsApp] duplicate delivery of %s, skipping", message_id)
        return Response(status_code=200)

    background_tasks.add_task(mark_whatsapp_read_and_typing, message_id)
    background_tasks.add_task(process_whatsapp_message, from_number, message_id, user_text, voice_media_id)
    return Response(status_code=200)





























































