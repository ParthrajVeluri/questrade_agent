"""Capture microphone audio and transcribe speech with Faster Whisper."""

import queue
import time

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

from config import SpeechToTextSettings, settings

# Whisper models expect 16 kHz audio.
SAMPLE_RATE = 16000


class VoiceListener:
    """Listen for speech, stop after silence, and return transcribed text."""

    def __init__(self, options: SpeechToTextSettings = settings.speech_to_text) -> None:
        """Load the Whisper model named in the settings."""
        self.options = options
        self.model = WhisperModel(
            options.model_size, device=options.device, compute_type=options.compute_type
        )

    def listen_until_silence(self) -> str:
        """Record one utterance and return its transcription, or ""."""
        audio = self._record_utterance()
        if audio is None:
            return ""
        text = self._transcribe(audio)
        print(f"You said: {text}")
        return text

    def _record_utterance(self) -> np.ndarray | None:
        """Record until speech is followed by silence; None if nobody spoke."""
        chunks: queue.Queue[np.ndarray] = queue.Queue()

        def on_audio(indata, _frames, _time_info, status) -> None:
            if status:
                print(status, flush=True)
            chunks.put(indata[:, 0].copy())

        speech: list[np.ndarray] = []
        speech_started_at = silence_started_at = None
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=on_audio,
        ):
            print("Listening...")
            listening_since = time.monotonic()
            while True:
                chunk = chunks.get()
                now = time.monotonic()

                if self._loudness(chunk) > self.options.silence_threshold:
                    speech.append(chunk)
                    speech_started_at = speech_started_at or now
                    silence_started_at = None
                elif speech_started_at is None:
                    if now - listening_since >= self.options.max_wait_seconds:
                        return None
                else:
                    silence_started_at = silence_started_at or now
                    if (
                        now - silence_started_at >= self.options.silence_seconds
                        and now - speech_started_at >= self.options.min_speech_seconds
                    ):
                        return np.concatenate(speech)

    @staticmethod
    def _loudness(chunk: np.ndarray) -> float:
        """Return the root-mean-square level of one audio chunk."""
        return float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size else 0.0

    def _transcribe(self, audio: np.ndarray | str) -> str:
        """Transcribe samples or an audio file."""
        segments, _ = self.model.transcribe(
            audio, language=self.options.language, vad_filter=True
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    def transcribe_file(self, filename: str) -> str:
        """Transcribe a local audio file; intended for manual testing."""
        return self._transcribe(filename)


if __name__ == "__main__":
    from pathlib import Path

    sample = Path(__file__).with_name("sample.wav")
    print("Transcribed text:", VoiceListener().transcribe_file(str(sample)))
