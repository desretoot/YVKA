from __future__ import annotations

import re

_IMAGE_TRIGGERS = (
    r"\bнарис",
    r"\bрисуй\b",
    r"\bпокажи",
    r"\bпокажешь",
    r"\bпокажись\b",
    r"\bфотк",
    r"\bфото",
    r"\bфотограф",
    r"\bкартинк",
    r"\bселфи",
    r"\bselfie",
    r"\bснимо",
    r"\bснимок",
    r"\bснимись",
    r"\bdraw\b",
    r"\bpicture\b",
    r"\bpic\b",
    r"\bphoto\b",
    r"\bimage\b",
    r"\bgenerate\b",
    r"\bsend.*pic",
    r"\bодень",
    r"\bодет",
    r"\bпереоден",
    r"\bнюдс",
    r"\bnudes?\b",
    r"\bнижн.{0,5}бель",
    r"\bв белье\b",
    r"\bбикини\b",
    r"\bкупальник",
    r"\bхочу.{0,15}увидеть\b",
    r"\bпришли.{0,15}(?:фот|картин|селфи|снимок|нюдс|бель|сись|поп)",
    r"\bкинь.{0,15}(?:фот|картин|селфи|снимок|нюдс|бель|сись|поп)",
    r"\bскинь.{0,15}(?:фот|картин|селфи|снимок|нюдс|бель|сись|поп|себя)",
)

_IMAGE_RE = re.compile("|".join(_IMAGE_TRIGGERS), re.IGNORECASE)


def is_image_request(text: str) -> bool:
    """Quick keyword-based intent detection. Returns True if user is asking for a picture."""
    if not text:
        return False
    return bool(_IMAGE_RE.search(text))
