from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from telethon import TelegramClient, events

from app.config import load_settings
from app.db import Database
from app.generator import YukaGenerator
from app.handlers import BotContext, handle_message
from app.llm import OllamaClient
from app.memory import MemoryService
from app.prompter import Prompter
from app.queue import ChatLimiter, ImageQueue
from app.tts import TTSService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("yuka")


def _save_qr_image(url: str) -> str:
    import qrcode as qrcode_lib
    qr = qrcode_lib.QRCode(error_correction=qrcode_lib.constants.ERROR_CORRECT_M, border=4)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    path = Path(__file__).parent.parent / "qr_login.png"
    img.save(str(path))
    return str(path)


async def _qr_login_loop(client: TelegramClient) -> None:
    qr_path = Path(__file__).parent.parent / "qr_login.png"
    attempt = 0
    while True:
        attempt += 1
        qr = await client.qr_login()
        _save_qr_image(qr.url)
        print("\n" + "=" * 60)
        if attempt == 1:
            print(f"QR saved → {qr_path}")
            print("Open the image and scan it:")
            print("  Telegram → Settings → Devices → Link Desktop Device")
        else:
            print(f"QR refreshed (attempt {attempt}) → {qr_path}")
        print("=" * 60 + "\n")
        try:
            await qr.wait(timeout=25)
            return
        except asyncio.TimeoutError:
            print("QR expired, generating a new one…")
        except Exception as e:
            if "SessionPasswordNeededError" in type(e).__name__:
                raise
            raise


async def run() -> None:
    settings = load_settings()

    db_path = Path(settings.database_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    db = Database(str(db_path))
    llm = OllamaClient(settings)
    memory = MemoryService(db, llm, settings)
    prompter = Prompter(settings)

    tts: TTSService | None = None
    if settings.tts_enabled:
        try:
            tts = TTSService(settings)
            tts.load()
        except Exception:
            logger.exception("TTS load failed, voice replies disabled")
            tts = None

    generator = YukaGenerator(settings)
    logger.info("Loading SDXL pipeline (this can take a couple of minutes)...")
    generator.load()

    logger.info("Warming up generator...")
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(
        None,
        generator.generate,
        "yuka_v1, 1girl, solo, smile, simple background",
        "worst quality, low quality",
    )
    logger.info("Warmup done — first user request will be instant.")

    image_queue = ImageQueue(max_waiting=5)
    chat_limiter = ChatLimiter(max_concurrent=2)

    client = TelegramClient(settings.tg_session_name, settings.tg_api_id, settings.tg_api_hash)
    await client.connect()

    if not await client.is_user_authorized():
        if settings.tg_login_mode == "qr":
            await _qr_login_loop(client)
        else:
            await client.start()

    me = await client.get_me()
    me_id = int(me.id)
    logger.info("Yuka started as @%s (id=%s)", me.username, me_id)

    ctx = BotContext(
        settings=settings,
        db=db,
        llm=llm,
        memory=memory,
        prompter=prompter,
        generator=generator,
        image_queue=image_queue,
        chat_limiter=chat_limiter,
        client=client,
        me_id=me_id,
        tts=tts,
    )

    @client.on(events.NewMessage(incoming=True))
    async def _on_message(event):
        try:
            await handle_message(ctx, event)
        except Exception:
            logger.exception("Unhandled error in message handler")

    asyncio.create_task(_proactive_loop(ctx, client))

    try:
        await client.run_until_disconnected()
    finally:
        generator.cleanup()


async def _proactive_loop(ctx: BotContext, client: TelegramClient) -> None:
    await asyncio.sleep(300)  # не стартуем сразу — ждём пока бот прогреется
    while True:
        if ctx.settings.proactive_enabled:
            try:
                users = ctx.db.get_users_for_proactive(ctx.settings.proactive_hours)
                for user in users:
                    try:
                        mood = ctx.db.get_mood(user["tg_user_id"], user["tg_chat_id"])
                        from datetime import datetime, timezone
                        last = datetime.fromisoformat(user["last_msg_at"])
                        hours_silent = (datetime.now(timezone.utc) - last.replace(tzinfo=timezone.utc)).total_seconds() / 3600
                        msg = await ctx.llm.proactive_message(
                            persona_prompt=ctx.settings.bot_persona_prompt,
                            mood=mood,
                            hours_silent=hours_silent,
                        )
                        await client.send_message(user["tg_user_id"], msg)
                        ctx.db.mark_proactive_sent(user["tg_user_id"], user["tg_chat_id"])
                        logger.info("Proactive message sent to user=%d", user["tg_user_id"])
                    except Exception:
                        logger.exception("Proactive failed for user=%d", user["tg_user_id"])
            except Exception:
                logger.exception("Proactive loop error")
        await asyncio.sleep(1800)  # проверяем каждые 30 минут


if __name__ == "__main__":
    asyncio.run(run())
