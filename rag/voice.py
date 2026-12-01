"""Voice input: speech -> text with Whisper, so employees can ASK IN TELUGU BY VOICE.

Set the WHISPER_MODEL environment variable to your own fine-tuned Telugu Whisper
model on Hugging Face (from the telugu-asr-whisper project). If it isn't set,
the standard multilingual "openai/whisper-small" model is used.
"""
from __future__ import annotations

import os


def make_transcriber(model_id: str | None = None, language: str = "telugu"):
    from transformers import pipeline

    asr = pipeline(
        "automatic-speech-recognition",
        model=model_id or os.environ.get("WHISPER_MODEL", "openai/whisper-small"),
        chunk_length_s=30,
    )

    def transcribe(audio_path: str, lang: str | None = None) -> str:
        """lang: "telugu", "english", or None to auto-detect."""
        kwargs = {"generate_kwargs": {"language": lang or language, "task": "transcribe"}} if (lang or language) else {}
        return asr(audio_path, **kwargs)["text"].strip()

    return transcribe
