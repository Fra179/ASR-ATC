import argparse
import sys
from collections.abc import Iterable, Iterator

import numpy as np
import whisper

from models.base import SAMPLE_RATE, TranscriberOOMError, TranscriptionResult, TranscriptionTask, load_audio, select_device
from models.whisper_prompt import build_initial_prompt

MODELS = {
    "tiny",
    "base",
    "small",
    "medium",
    "large",
    "large-v2",
    "large-v3",
    "turbo",
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default="small",
        choices=sorted(MODELS),
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--language", default="en")
    parser.add_argument(
        "--inject-context",
        action="store_true",
    )

class WhisperTranscriber:
    def __init__(self, model_name: str, device: str, language: str, inject_context: bool):

        self.model_name = model_name
        self.device = device
        self.language = language
        self.sample_rate = SAMPLE_RATE
        self.inject_context = inject_context

        print(f"Loading Whisper '{model_name}' on {device}...")
        self._model = whisper.load_model(model_name, device=device)
        self._fp16 = device == "cuda"

    def load_audio(self, path: str) -> np.ndarray:
        return load_audio(path, self.sample_rate)

    def transcribe_stream(self, tasks: Iterable[TranscriptionTask]) -> Iterator[TranscriptionResult]:
        import torch

        for task in tasks:
            initial_prompt = (
                build_initial_prompt(task.info) if self.inject_context and task.info is not None else None
            )
            try:
                result = self._model.transcribe(
                    task.audio_slice,
                    language=self.language,
                    fp16=self._fp16,
                    condition_on_previous_text=False,
                    initial_prompt=initial_prompt,
                )
            except torch.cuda.OutOfMemoryError as e:
                raise TranscriberOOMError(str(e)) from e
            yield TranscriptionResult(task=task, hypothesis=result["text"], context_used=bool(initial_prompt))


def create_transcriber(args: argparse.Namespace) -> WhisperTranscriber:
    device = select_device(args.cpu)
    return WhisperTranscriber(args.model, device, args.language, args.inject_context)
