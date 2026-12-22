"""Optional spoken responses through a local text-to-speech engine.

Audio packages are imported only when speech is enabled, so text mode works
without any audio libraries.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from config import settings
from display.console import debug

MODEL_DIR = Path(__file__).resolve().parent / "tts_soundpacks"


def _load_pyttsx3() -> Callable[[str], None]:
    import pyttsx3

    options = settings.text_to_speech.pyttsx3
    engine = pyttsx3.init()
    engine.setProperty("voice", options.voice)
    engine.setProperty("rate", options.rate)
    engine.setProperty("volume", options.volume)

    def speak(text: str) -> None:
        engine.say(text)
        engine.runAndWait()

    return speak


def _load_kokoro() -> Callable[[str], None]:
    import sounddevice
    from kokoro_onnx import Kokoro

    options = settings.text_to_speech.kokoro
    engine = Kokoro(
        str(MODEL_DIR / "kokoro-v1.0.onnx"),
        str(MODEL_DIR / "voices-v1.0.bin"),
    )

    def speak(text: str) -> None:
        samples, sample_rate = engine.create(
            text, voice=options.voice, speed=options.speed, lang=options.language
        )
        sounddevice.play(samples, sample_rate)
        sounddevice.wait()

    return speak


_ENGINES = {"pyttsx3": _load_pyttsx3, "kokoro": _load_kokoro}


class TTS:
    """Speak text with the configured engine, or do nothing when disabled."""

    def __init__(self) -> None:
        self._speak: Callable[[str], None] | None = None
        if not settings.text_to_speech.enabled:
            return
        try:
            self._speak = _ENGINES[settings.text_to_speech.engine]()
        except Exception as error:
            print(f"Text-to-speech unavailable: {error}")

    def speak(self, text: str) -> None:
        """Speak non-empty text; playback problems never stop the assistant."""
        if self._speak is None or not text.strip():
            return
        try:
            self._speak(text)
        except Exception as error:
            debug(f"[tts] speech unavailable: {error}")
