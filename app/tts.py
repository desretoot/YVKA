from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import torch

from app.config import Settings

logger = logging.getLogger(__name__)


_SILERO_MODEL_URL = "https://models.silero.ai/models/tts/ru/v4_ru.pt"


class TTSService:
    """Silero v4 ru TTS with optional pitch shift for anime-style voice."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._model = None
        self._sample_rate = settings.tts_sample_rate
        self._speaker = settings.tts_voice
        self._pitch = settings.tts_pitch

    def load(self) -> None:
        model_dir = Path("data")
        model_dir.mkdir(exist_ok=True)
        model_path = model_dir / "silero_v4_ru.pt"

        if not model_path.exists():
            logger.info("Downloading Silero v4 ru TTS model (~60MB)...")
            torch.hub.download_url_to_file(_SILERO_MODEL_URL, str(model_path))

        importer = torch.package.PackageImporter(str(model_path))
        self._model = importer.load_pickle("tts_models", "model")
        self._model.to(torch.device("cpu"))
        logger.info(
            "TTS ready: speaker=%s, pitch=%.2f, sr=%d",
            self._speaker, self._pitch, self._sample_rate,
        )

    def synthesize(self, text: str) -> tuple[bytes, int]:
        """Return (ogg_opus_bytes, duration_seconds). Blocking — call in executor."""
        if self._model is None:
            raise RuntimeError("TTS not loaded — call load() first")
        text = (text or "").strip()
        if not text:
            raise ValueError("Empty text")
        if len(text) > 800:
            text = text[:800].rsplit(" ", 1)[0] + "..."

        audio = self._model.apply_tts(
            text=text,
            speaker=self._speaker,
            sample_rate=self._sample_rate,
            put_accent=True,
            put_yo=True,
        )

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "out.wav")
            ogg_path = os.path.join(tmp, "out.ogg")

            self._save_wav(audio, wav_path)
            duration = self._wav_to_ogg(wav_path, ogg_path)
            with open(ogg_path, "rb") as f:
                return f.read(), int(duration)

    def _save_wav(self, audio_tensor, path: str) -> None:
        samples = (audio_tensor.numpy() * 32767).clip(-32768, 32767).astype("int16")
        with wave.open(path, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(self._sample_rate)
            f.writeframes(samples.tobytes())

    def _wav_to_ogg(self, wav_path: str, ogg_path: str) -> float:
        # Pitch shift trick: change sample rate then resample back
        # asetrate=sr*pitch, aresample=sr → pitch goes up, duration stays similar
        filters = []
        if abs(self._pitch - 1.0) > 0.01:
            target = int(self._sample_rate * self._pitch)
            filters.append(f"asetrate={target},aresample={self._sample_rate}")
        af_arg = ["-af", ",".join(filters)] if filters else []

        subprocess.run(
            [
                "ffmpeg", "-i", wav_path,
                *af_arg,
                "-c:a", "libopus", "-b:a", "48k",
                "-ac", "1", "-ar", "48000",
                ogg_path, "-y", "-loglevel", "error",
            ],
            check=True,
        )
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                ogg_path,
            ],
            capture_output=True, text=True,
        )
        return float(probe.stdout.strip() or "0")
