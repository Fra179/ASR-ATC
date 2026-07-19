import argparse
from collections.abc import Iterable, Iterator

import numpy as np

from models.base import TranscriberOOMError, TranscriptionResult, TranscriptionTask, load_audio, select_device
from models.whisper import check_vram_compatibility
from models.whisper_prompt import build_initial_prompt

MODEL_IDS = {
    "small": "jlvdoorn/whisper-small.en-atco2-asr",
    "large-v3": "jlvdoorn/whisper-large-v3-atco2-asr",
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default="small",
        choices=sorted(MODEL_IDS),
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
    )
    parser.add_argument(
        "--inject-context",
        action="store_true",
    )


class WhisperAtcoTranscriber:
    def __init__(self, model_size: str, device: str, inject_context: bool):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        model_id = MODEL_IDS[model_size]
        self.model_name = model_id
        self.device = device
        self.inject_context = inject_context

        print(f"Loading Whisper-ATCO2 '{model_id}' on {device}...")
        self._processor = AutoProcessor.from_pretrained(model_id)
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype="auto", device_map=device)
        self.sample_rate = self._processor.feature_extractor.sampling_rate

        is_multilingual = getattr(self._model.generation_config, "is_multilingual", False)
        self._gen_kwargs = {"language": "en", "task": "transcribe"} if is_multilingual else {}

    def load_audio(self, path: str) -> np.ndarray:
        return load_audio(path, self.sample_rate)

    def transcribe_stream(self, tasks: Iterable[TranscriptionTask]) -> Iterator[TranscriptionResult]:
        import torch

        for task in tasks:
            prompt_ids = None
            if self.inject_context and task.info is not None:
                prompt_text = build_initial_prompt(task.info)
                prompt_ids = self._processor.get_prompt_ids(prompt_text, return_tensors="pt").to(self._model.device)

            inputs = self._processor([task.audio_slice], sampling_rate=self.sample_rate, return_tensors="pt")
            inputs.to(self._model.device, dtype=self._model.dtype)

            try:
                generated_ids = self._model.generate(
                    input_features=inputs.input_features, prompt_ids=prompt_ids, **self._gen_kwargs
                )
            except torch.cuda.OutOfMemoryError as e:
                raise TranscriberOOMError(str(e)) from e

            hypothesis = self._processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            yield TranscriptionResult(task=task, hypothesis=hypothesis, context_used=prompt_ids is not None)


def create_transcriber(args: argparse.Namespace) -> WhisperAtcoTranscriber:
    device = select_device(args.cpu)
    check_vram_compatibility(args.model, device, args.force)
    return WhisperAtcoTranscriber(args.model, device, args.inject_context)
