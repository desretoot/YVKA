from __future__ import annotations

import logging

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)


CHARACTER_PREFIX = (
    "yuka_v1, 1girl, solo, blue hair, orange twintails, two-tone hair, amber eyes"
)
QUALITY_SUFFIX = "score_9, masterpiece, best quality"
NEGATIVE = (
    "worst quality, low quality, blurry, bad anatomy, extra limbs, "
    "watermark, monochrome, greyscale, sketch"
)


_SYSTEM = f"""You are a Stable Diffusion XL prompt engineer for anime art.
Convert the user's casual message (any language) into a concise English tag-based SD prompt.

Rules:
1. Output ONLY the comma-separated tags between the required prefix and suffix.
2. The full prompt MUST start exactly with: {CHARACTER_PREFIX},
3. The full prompt MUST end exactly with: {QUALITY_SUFFIX}
4. Between start and end, add scene / clothing / pose / expression / location tags.
5. Keep total under 120 words. No explanations, no markdown.

Example:
Input: "Юка на пляже в купальнике"
Output: {CHARACTER_PREFIX}, swimsuit, bikini, at the beach, sand, ocean, sunny day, looking at viewer, smile, {QUALITY_SUFFIX}"""


class Prompter:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._url = settings.ollama_url.rstrip("/")

    async def build(self, user_text: str, history: list[dict] | None = None) -> tuple[str, str]:
        try:
            generated = await self._ollama(user_text, history or [])
            prompt = self._sanitize(generated)
            return prompt, NEGATIVE
        except Exception as exc:
            logger.warning("Ollama prompt build failed (%s: %s), using fallback", type(exc).__name__, exc)
            return self._fallback(user_text), NEGATIVE

    async def _ollama(self, user_text: str, history: list[dict]) -> str:
        recent = history[-6:] if history else []
        ctx_lines = []
        for m in recent:
            label = "User" if m["role"] == "user" else "Yuka"
            ctx_lines.append(f"{label}: {m['text']}")
        ctx_block = "\n".join(ctx_lines)
        user_content = (
            f"Recent conversation context:\n{ctx_block}\n\nCurrent request: {user_text}"
            if ctx_block else user_text
        )
        async with httpx.AsyncClient(timeout=self._settings.ollama_generate_timeout) as client:
            resp = await client.post(
                f"{self._url}/api/chat",
                json={
                    "model": self._settings.ollama_prompt_model,
                    "messages": [
                        {"role": "system", "content": _SYSTEM},
                        {"role": "user", "content": user_content},
                    ],
                    "think": False,
                    "stream": False,
                    "options": {"temperature": 0.7, "num_predict": 250},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return (data.get("message", {}).get("content") or "").strip()

    @staticmethod
    def _sanitize(prompt: str) -> str:
        prompt = prompt.replace("\n", ", ").strip()
        if "yuka_v1" not in prompt.lower():
            prompt = f"{CHARACTER_PREFIX}, {prompt}"
        if "score_9" not in prompt.lower():
            prompt = f"{prompt}, {QUALITY_SUFFIX}"
        return prompt

    @staticmethod
    def _fallback(user_text: str) -> str:
        text_lower = user_text.lower()
        scene_tags: list[str] = []

        keywords = {
            ("купальник", "swimsuit", "бикини", "bikini"):
                "swimsuit, bikini, at the beach",
            ("школ", "school", "форм", "uniform"):
                "school uniform, classroom",
            ("пижам", "pajama", "ночн"):
                "pajamas, bedroom, night",
            ("кафе", "cafe", "кофе", "coffee"):
                "cafe, sitting, coffee cup, warm lighting",
            ("лес", "forest", "природ", "nature"):
                "forest, nature, outdoors, dappled sunlight",
            ("дождь", "rain"):
                "rainy day, umbrella, wet hair",
            ("снег", "snow", "зим", "winter"):
                "winter, snow, scarf, coat",
            ("улыб", "smil", "smile", "happy"):
                "smile, happy expression",
            ("грустн", "sad"):
                "sad expression, melancholic",
            ("читает", "read", "книг", "book"):
                "reading a book, holding book",
            ("спортзал", "тренир", "gym"):
                "sportswear, gym, dynamic pose",
            ("кимоно", "юката", "kimono", "yukata"):
                "kimono, traditional clothing, japanese architecture",
        }

        for keys, tag in keywords.items():
            if any(k in text_lower for k in keys):
                scene_tags.append(tag)

        scene = ", ".join(scene_tags) if scene_tags else "looking at viewer, smile, upper body"
        return f"{CHARACTER_PREFIX}, {scene}, {QUALITY_SUFFIX}"
