from __future__ import annotations

import asyncio
import io
import logging
import re
import random
from datetime import datetime
from functools import partial

from telethon import TelegramClient, events
from telethon.tl.custom.message import Message
from telethon.tl.functions.messages import SendReactionRequest
from telethon.tl.types import ReactionEmoji

from app.config import Settings
from app.db import Database
from app.generator import YukaGenerator
from app.intent import is_image_request
from app.llm import OllamaClient
from app.memory import MemoryService
from app.prompter import Prompter
from app.queue import (
    ChatLimiter,
    ImageQueue,
    generating_message,
    overload_message,
    progress_message,
    waiting_message,
)
from app.tts import TTSService

from telethon.tl.types import DocumentAttributeAudio

logger = logging.getLogger(__name__)

_DAYS_RU = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]

_SLEEP_START = 1   # 01:00
_SLEEP_END = 8     # 08:00
_REACTION_CHANCE = 0.20  # 20% случайных реакций
_REACTION_EMOJIS = ["❤️", "🥰", "😊", "🤗", "😘", "💕", "👀", "🔥"]

_STICKER_EXCUSES = [
    "ой, у меня опять стикеры не грузятся 😅 напиши словами?",
    "слушай, тг так блокируют что я даже стикеры не вижу 😭",
    "блин, стикер не открылся… что там было?",
    "у меня вместо стикеров серый квадратик 🤷‍♀️ напишешь?",
    "опять стикеры лагают… скажи лучше словами 🙈",
]


def _time_context() -> str:
    now = datetime.now()
    return f"{_DAYS_RU[now.weekday()]}, {now.strftime('%H:%M')}"


def _is_sleep_time() -> bool:
    h = datetime.now().hour
    return _SLEEP_START <= h < _SLEEP_END


async def _send_reaction(ctx: BotContext, event: events.NewMessage.Event) -> bool:
    """Try to react with a random emoji. Returns True on success."""
    try:
        await ctx.client(SendReactionRequest(
            peer=await event.get_input_chat(),
            msg_id=event.id,
            reaction=[ReactionEmoji(emoticon=random.choice(_REACTION_EMOJIS))],
        ))
        return True
    except Exception:
        return False


async def _handle_command(ctx: BotContext, event: events.NewMessage.Event, text: str) -> bool:
    """Returns True if command was handled."""
    parts = text.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""
    tg_user_id = int(event.sender_id)
    tg_chat_id = int(event.chat_id)

    if cmd in ("/clear", "/reset"):
        stats = ctx.db.clear_user_data(tg_user_id)
        ctx.last_image_prompts.pop(tg_user_id, None)
        await event.respond(
            f"Стёрла всё: {stats['messages']} сообщений, {stats['memory']} фактов. Начнём заново~"
        )
        return True

    if cmd == "/profile":
        facts = ctx.db.get_all_memory(tg_user_id)
        if not facts:
            await event.respond("Пока ничего о тебе не помню.")
            return True
        by_cat: dict[str, list[str]] = {}
        for f in facts:
            by_cat.setdefault(f["category"], []).append(
                f"• {f['fact_text']} _(conf: {f['confidence']:.2f})_"
            )
        lines = ["**Что я о тебе помню:**\n"]
        cat_names = {"profile": "Профиль", "preference": "Предпочтения", "episode": "События"}
        for cat in ("profile", "preference", "episode"):
            if cat in by_cat:
                lines.append(f"\n__{cat_names[cat]}__")
                lines.extend(by_cat[cat])
        mood = ctx.db.get_mood(tg_user_id, tg_chat_id)
        lines.append(f"\n_Моё настроение: {mood}_")
        await event.respond("\n".join(lines))
        return True

    if cmd == "/forget":
        if not arg:
            await event.respond("Использование: /forget <слово или фраза>")
            return True
        n = ctx.db.forget_memory(tg_user_id, arg)
        await event.respond(f"Забыла {n} фактов, связанных с '{arg}'." if n else f"Ничего про '{arg}' и не помнила.")
        return True

    if cmd == "/regen":
        last = ctx.last_image_prompts.get(tg_user_id)
        if not last:
            await event.respond("Ещё ни одного фото для тебя не делала — нечего перегенерировать.")
            return True
        positive, negative = last
        await _regenerate_image(ctx, event, positive, negative)
        return True

    if cmd == "/help":
        await event.respond(
            "**Команды:**\n"
            "/profile — что я о тебе помню\n"
            "/forget <слово> — забыть факт\n"
            "/regen — перегенерить последнее фото\n"
            "/clear — стереть всё (память + историю)\n"
        )
        return True

    return False


async def _regenerate_image(
    ctx: BotContext, event: events.NewMessage.Event, positive: str, negative: str
) -> None:
    s = ctx.settings
    style = s.bot_persona_style
    if ctx.image_queue.is_full:
        await event.respond(overload_message(style))
        return
    position = await ctx.image_queue.enter()
    try:
        if position > 0:
            await event.respond(waiting_message(position, style))
        async with ctx.image_queue.lock():
            await event.respond(generating_message(style))
            progress_task = asyncio.create_task(_image_progress_loop(event, style))
            loop = asyncio.get_event_loop()
            try:
                async with ctx.client.action(event.chat_id, "photo"):
                    png = await loop.run_in_executor(
                        None, partial(ctx.generator.generate, positive, negative)
                    )
            except Exception as exc:
                progress_task.cancel()
                logger.exception("Regen failed")
                await event.respond(f"Не получилось: {str(exc)[:200]}")
                return
            progress_task.cancel()
            buf = io.BytesIO(png)
            buf.name = "yuka.png"
            await event.respond(file=buf)
    finally:
        await ctx.image_queue.leave()


class BotContext:
    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        llm: OllamaClient,
        memory: MemoryService,
        prompter: Prompter,
        generator: YukaGenerator,
        image_queue: ImageQueue,
        chat_limiter: ChatLimiter,
        client: TelegramClient,
        me_id: int,
        tts: TTSService | None = None,
    ):
        self.settings = settings
        self.db = db
        self.llm = llm
        self.memory = memory
        self.prompter = prompter
        self.generator = generator
        self.image_queue = image_queue
        self.chat_limiter = chat_limiter
        self.client = client
        self.me_id = me_id
        self.tts = tts
        self.last_image_prompts: dict[int, tuple[str, str]] = {}
        self.last_sticker_excuse: dict[int, int] = {}  # user_id → last index used


def _is_allowed(ctx: BotContext, user_id: int) -> bool:
    return not ctx.settings.allowed_user_ids or user_id in ctx.settings.allowed_user_ids


async def _should_reply(event: events.NewMessage.Event, me_id: int, aliases: list[str]) -> bool:
    if event.is_private:
        return True

    if not event.is_group:
        return False

    if event.mentioned:
        return True

    if event.is_reply:
        reply_to = await event.get_reply_message()
        if isinstance(reply_to, Message) and reply_to.sender_id == me_id:
            return True

    text = (event.raw_text or "").lower()
    for alias in aliases:
        if alias and re.search(rf"\b{re.escape(alias)}\b", text):
            return True
    return False


async def handle_message(ctx: BotContext, event: events.NewMessage.Event) -> None:
    sender = await event.get_sender()
    if getattr(sender, "bot", False):
        return
    if int(event.sender_id) == ctx.me_id:
        return

    transcribed: str | None = None
    if event.voice or event.audio:
        try:
            audio_bytes = await event.download_media(file=bytes)
            transcribed = await ctx.llm.transcribe_voice(audio_bytes)
            logger.info("Voice from user=%d transcribed: %s", event.sender_id, transcribed[:80])
        except Exception:
            logger.exception("Voice transcription failed")
            return

    if not transcribed and getattr(event, "sticker", None):
        try:
            uid = int(event.sender_id)
            last_idx = ctx.last_sticker_excuse.get(uid, -1)
            choices = [i for i in range(len(_STICKER_EXCUSES)) if i != last_idx]
            idx = random.choice(choices)
            ctx.last_sticker_excuse[uid] = idx
            await event.respond(_STICKER_EXCUSES[idx])
        except Exception:
            logger.exception("Sticker reply failed")
        return

    if not transcribed and (not event.raw_text or not event.raw_text.strip()):
        return

    should_reply = False
    if event.is_private:
        should_reply = True
    elif ctx.settings.tg_enable_group_replies:
        should_reply = await _should_reply(event, ctx.me_id, ctx.settings.tg_group_aliases)
    if not should_reply:
        return

    if not _is_allowed(ctx, int(event.sender_id)):
        return

    text = transcribed or event.raw_text.strip()

    if text.startswith("/") and not transcribed:
        if await _handle_command(ctx, event, text):
            return

    if (
        not transcribed
        and len(text) < 30
        and "?" not in text
        and not text.startswith("/")
        and random.random() < _REACTION_CHANCE
    ):
        if await _send_reaction(ctx, event):
            return

    if is_image_request(text):
        await _handle_image(ctx, event, text)
    else:
        await _handle_chat(ctx, event, text, was_voice=bool(transcribed))


def _get_cached_summary(ctx: BotContext, tg_user_id: int, tg_chat_id: int) -> str:
    total = ctx.db.count_messages(tg_user_id)
    if total <= ctx.settings.max_context_messages:
        return ""
    cached = ctx.db.get_summary(tg_user_id, tg_chat_id)
    return cached[0] if cached else ""


async def _background_summary_update(ctx: BotContext, tg_user_id: int, tg_chat_id: int) -> None:
    s = ctx.settings
    total = ctx.db.count_messages(tg_user_id)
    if total <= s.max_context_messages:
        return
    cached = ctx.db.get_summary(tg_user_id, tg_chat_id)
    if cached and total - cached[1] < s.summary_refresh_every:
        return
    older = ctx.db.get_older_messages(tg_user_id, s.max_context_messages)
    if not older:
        return
    try:
        summary_text = await ctx.llm.summarize_context(messages=older)
        ctx.db.save_summary(tg_user_id, tg_chat_id, summary_text, total)
    except Exception:
        logger.exception("Context summarization failed")


async def _handle_chat(
    ctx: BotContext, event: events.NewMessage.Event, text: str, *, was_voice: bool = False
) -> None:
    s = ctx.settings
    tg_user_id = int(event.sender_id)
    tg_chat_id = int(event.chat_id)
    tg_msg_id = int(event.id)

    ctx.db.add_message(
        tg_user_id=tg_user_id,
        tg_chat_id=tg_chat_id,
        tg_msg_id=tg_msg_id,
        role="user",
        text=text,
    )

    async with ctx.chat_limiter.slot():
        history = ctx.db.get_recent_messages(tg_user_id=tg_user_id, limit=s.max_context_messages)
        memory_snippets = await ctx.memory.retrieve_for_prompt(tg_user_id=tg_user_id, user_text=text)
        summary = _get_cached_summary(ctx, tg_user_id, tg_chat_id)
        mood = ctx.db.get_mood(tg_user_id, tg_chat_id)

        persona = s.bot_persona_prompt
        if _is_sleep_time():
            persona += (
                "\n\nСейчас глубокая ночь, ты только что проснулась от его сообщения. "
                "Отвечай заспанно, коротко, может быть слегка ворчливо или мило-сонно. "
                "Один-два коротких предложения, без эмодзи."
            )
        try:
            reply = await ctx.llm.chat_reply(
                user_text=text,
                persona_prompt=persona,
                memory_snippets=memory_snippets,
                history=history,
                summary=summary,
                mood=mood,
                time_context=_time_context(),
            )
        except Exception:
            logger.exception("Chat LLM call failed")
            reply = "Я немного задумалась, повтори чуть позже."

    try:
        await ctx.client.send_read_acknowledge(tg_chat_id, max_id=tg_msg_id)
    except Exception:
        pass

    reply_as_voice = bool(was_voice and ctx.tts)
    action_name = "record-voice" if reply_as_voice else "typing"
    typing_seconds = min(max(len(reply) * 0.04, 1.5), 5.0)
    try:
        async with ctx.client.action(tg_chat_id, action_name):
            await asyncio.sleep(typing_seconds)
    except Exception:
        pass

    sent = await _send_reply(ctx, event, reply, as_voice=reply_as_voice)
    ctx.db.add_message(
        tg_user_id=tg_user_id,
        tg_chat_id=tg_chat_id,
        tg_msg_id=int(sent.id),
        role="assistant",
        text=reply,
    )

    asyncio.create_task(_background_memory_update(ctx, tg_user_id, tg_msg_id))
    asyncio.create_task(_background_mood_update(ctx, tg_user_id, tg_chat_id))
    asyncio.create_task(_background_summary_update(ctx, tg_user_id, tg_chat_id))


async def _background_memory_update(ctx: BotContext, tg_user_id: int, source_msg_id: int) -> None:
    try:
        dialogue = ctx.db.get_recent_messages(
            tg_user_id=tg_user_id, limit=ctx.settings.max_context_messages
        )
        await ctx.memory.update_memory_from_dialogue(
            tg_user_id=tg_user_id,
            source_msg_id=source_msg_id,
            dialogue=dialogue,
        )
    except Exception:
        logger.exception("Memory update failed")


async def _background_mood_update(ctx: BotContext, tg_user_id: int, tg_chat_id: int) -> None:
    count = ctx.db.count_messages(tg_user_id)
    if count % 5 != 0:
        return
    try:
        dialogue = ctx.db.get_recent_messages(tg_user_id=tg_user_id, limit=6)
        current_mood = ctx.db.get_mood(tg_user_id, tg_chat_id)
        new_mood = await ctx.llm.determine_mood(dialogue=dialogue, current_mood=current_mood)
        if new_mood != current_mood:
            ctx.db.set_mood(tg_user_id, tg_chat_id, new_mood)
            logger.info("Mood updated for user=%d: %s → %s", tg_user_id, current_mood, new_mood)
    except Exception:
        logger.exception("Mood update failed")


def _maybe_split_message(text: str) -> list[str]:
    """Split message. Priority: LLM-supplied \\n\\n breaks → 50% chance sentence-based split."""
    text = text.strip()

    # LLM explicitly chose to split — respect that
    if "\n\n" in text:
        parts = [p.strip() for p in text.split("\n\n") if p.strip()]
        if len(parts) > 1:
            return parts[:3]

    if len(text) < 90:
        return [text]
    sentences = re.split(r"(?<=[.!?…])\s+", text)
    if len(sentences) < 2:
        return [text]
    if random.random() > 0.5:
        return [text]
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if not current:
            current = sent
        elif len(current) + len(sent) < 110:
            current = f"{current} {sent}"
        else:
            chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks[:3] if len(chunks) > 1 else [text]


async def _send_reply(
    ctx: BotContext,
    event: events.NewMessage.Event,
    text: str,
    *,
    as_voice: bool,
):
    """Send reply as voice (TTS) or text. Falls back to text if TTS fails."""
    if as_voice and ctx.tts and text:
        try:
            loop = asyncio.get_event_loop()
            ogg_bytes, duration = await loop.run_in_executor(
                None, ctx.tts.synthesize, text
            )
            buf = io.BytesIO(ogg_bytes)
            buf.name = "voice.ogg"
            return await ctx.client.send_file(
                event.chat_id,
                file=buf,
                voice_note=True,
                attributes=[DocumentAttributeAudio(duration=duration, voice=True)],
            )
        except Exception:
            logger.exception("TTS synth failed, sending text")

    chunks = _maybe_split_message(text)
    sent = None
    for i, chunk in enumerate(chunks):
        if i > 0:
            try:
                async with ctx.client.action(event.chat_id, "typing"):
                    await asyncio.sleep(min(max(len(chunk) * 0.04, 1.0), 3.0))
            except Exception:
                pass
        sent = await event.respond(chunk)
    return sent


async def _image_progress_loop(event: events.NewMessage.Event, style: str) -> None:
    """Send periodic 'still working' messages while image is being generated."""
    try:
        intervals = [60, 90, 120, 120]  # seconds between messages
        for delay in intervals:
            await asyncio.sleep(delay)
            try:
                await event.respond(progress_message(style))
            except Exception:
                pass
    except asyncio.CancelledError:
        return


async def _handle_image(ctx: BotContext, event: events.NewMessage.Event, text: str) -> None:
    s = ctx.settings
    style = s.bot_persona_style

    if ctx.image_queue.is_full:
        await event.respond(overload_message(style))
        return

    position = await ctx.image_queue.enter()
    try:
        if position > 0:
            await event.respond(waiting_message(position, style))

        async with ctx.image_queue.lock():
            await event.respond(generating_message(style))

            try:
                history = ctx.db.get_recent_messages(tg_user_id=int(event.sender_id), limit=6)
                positive, negative = await ctx.prompter.build(text, history=history)
            except Exception:
                logger.exception("Prompt build failed")
                await event.respond("Что-то с промптом не вышло, попробуй переформулировать.")
                return

            logger.info("user=%d generating: %s", event.sender_id, positive)
            ctx.last_image_prompts[int(event.sender_id)] = (positive, negative)

            progress_task = asyncio.create_task(_image_progress_loop(event, style))
            loop = asyncio.get_event_loop()
            try:
                async with ctx.client.action(event.chat_id, "photo"):
                    png = await loop.run_in_executor(
                        None,
                        partial(ctx.generator.generate, positive, negative),
                    )
            except Exception as exc:
                progress_task.cancel()
                logger.exception("Generation failed")
                err = str(exc)
                if "out of memory" in err.lower():
                    await event.respond("VRAM закончилась, дай мне отдохнуть~")
                else:
                    await event.respond(f"Не получилось: {err[:200]}")
                return
            progress_task.cancel()

            try:
                caption = await ctx.llm.photo_caption(
                    positive_prompt=positive,
                    persona_prompt=s.bot_persona_prompt,
                    history=history,
                )
            except Exception:
                logger.exception("Photo caption failed")
                caption = ""

            buf = io.BytesIO(png)
            buf.name = "yuka.png"
            if caption:
                await event.respond(caption, file=buf)
            else:
                await event.respond(file=buf)
    finally:
        await ctx.image_queue.leave()
