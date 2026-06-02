from __future__ import annotations

import asyncio
import logging
import random

logger = logging.getLogger(__name__)


_WAITING_SOFT = [
    "Сейчас иду переодеваться, подожди немного~",
    "Ой, я ещё с предыдущим занята, секундочку!",
    "Уже бегу позировать, дай минутку!",
    "Передо мной ещё {n} в очереди, я скоро!",
]
_WAITING_TSUNDERE = [
    "Не торопи меня, я не одна на свете!",
    "Передо мной ещё {n}, жди — не убудет.",
    "Ха, в очередь становись. Скоро твоя.",
    "Ну подожди, не разорваться же мне.",
]

_GENERATING_SOFT = [
    "Так, секундочку, делаю фото для тебя~",
    "Уже позирую, держи~",
    "Сейчас выйдет красиво, обещаю!",
]
_GENERATING_TSUNDERE = [
    "Только для тебя стараюсь, не привыкай.",
    "Ладно-ладно, фотографируюсь, не нуди.",
    "Готовлю, готовлю...",
]

_OVERLOAD_SOFT = (
    "Сейчас слишком много желающих, я не успеваю~ "
    "Попробуй чуть позже, ладно?"
)
_OVERLOAD_TSUNDERE = (
    "Я не разорванная! Очередь забита под завязку, приходи попозже."
)

_PROGRESS_SOFT = [
    "Подбираю свет, ещё минутку~",
    "Ой, тут такой кадр получается, чуть-чуть подожди!",
    "Делаю последние штрихи, скоро будет~",
    "Уже почти, обещаю!",
    "Чуть-чуть терпения, рисую красоту для тебя.",
]
_PROGRESS_TSUNDERE = [
    "Не дёргайся, я стараюсь.",
    "Ну подожди ещё, идеал не из воздуха берётся.",
    "Шедевр в процессе, не нуди.",
    "Сейчас, сейчас, не торопи.",
]


def progress_message(style: str) -> str:
    pool = _PROGRESS_TSUNDERE if style == "tsundere" else _PROGRESS_SOFT
    return random.choice(pool)


def waiting_message(queue_depth: int, style: str) -> str:
    pool = _WAITING_TSUNDERE if style == "tsundere" else _WAITING_SOFT
    msg = random.choice(pool)
    return msg.format(n=max(1, queue_depth))


def generating_message(style: str) -> str:
    pool = _GENERATING_TSUNDERE if style == "tsundere" else _GENERATING_SOFT
    return random.choice(pool)


def overload_message(style: str) -> str:
    return _OVERLOAD_TSUNDERE if style == "tsundere" else _OVERLOAD_SOFT


class ImageQueue:
    """Single-slot guard for GPU image generation.

    Generation is serialized via a Semaphore(1).
    `enter()` registers intent and returns the queue position.
    `is_full` checks against max_waiting to refuse new requests.
    Use `lock()` as an async context manager to perform the actual GPU work.
    """

    def __init__(self, max_waiting: int = 5):
        self._semaphore = asyncio.Semaphore(1)
        self._max_waiting = max_waiting
        self._waiting = 0
        self._lock = asyncio.Lock()

    @property
    def waiting(self) -> int:
        return self._waiting

    @property
    def is_full(self) -> bool:
        return self._waiting >= self._max_waiting

    async def enter(self) -> int:
        async with self._lock:
            position = self._waiting
            self._waiting += 1
            return position

    async def leave(self) -> None:
        async with self._lock:
            self._waiting = max(0, self._waiting - 1)

    def lock(self) -> asyncio.Semaphore:
        return self._semaphore


class ChatLimiter:
    """Caps concurrent Ollama chat calls so the LLM does not get overloaded."""

    def __init__(self, max_concurrent: int = 2):
        self._semaphore = asyncio.Semaphore(max_concurrent)

    def slot(self) -> asyncio.Semaphore:
        return self._semaphore
