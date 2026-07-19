import argparse
import itertools
import re
import sys
from collections.abc import Iterable, Iterator

import numpy as np

from metrics.atco2_info import AirportInfo
from models.base import (
    SAMPLE_RATE,
    TranscriberOOMError,
    TranscriptionResult,
    TranscriptionTask,
    load_audio,
    select_device,
)

MODEL_IDS = {
    "E2B": "google/gemma-4-E2B-it",
    "E4B": "google/gemma-4-E4B-it",
    "12B": "google/gemma-4-12B-it",
}

MODEL_IDS_QAT = {
    "E2B": "google/gemma-4-E2B-it-qat-q4_0-unquantized",
    "E4B": "google/gemma-4-E4B-it-qat-q4_0-unquantized",
    "12B": "google/gemma-4-12B-it-qat-q4_0-unquantized",
}

MODEL_CHECKPOINT_GB = {
    "E2B": 9.5,
    "E4B": 14.9,
    "12B": 22.3,
}

TRANSCRIBE_PROMPT = "Transcribe the following air traffic control speech segment into English text."

_BASE_INSTRUCTIONS = [
    "Only output the transcription, with no newlines.",
    'When transcribing numbers, write the digits, not words (e.g. "119.7" not "one one niner '
    'decimal seven", "160" not "one six zero").',
]

_CONTEXT_AWARE_INSTRUCTION = (
    "Prefer the callsigns and waypoints listed above when the audio is ambiguous, but "
    "transcribe exactly what is said if it clearly doesn't match any of them."
)

# Chat-template artifact seen trailing generated text in Gemma 4's audio examples (e.g. "<turn|>").
_TRAILING_SPECIAL_TOKEN = re.compile(r"<[^>]*>\s*$")


def _extract_generated_text(item) -> str:
    if isinstance(item, list):
        item = item[0]
    return item["generated_text"] if isinstance(item, dict) else item


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default="E4B",
        choices=sorted(MODEL_IDS),
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--max-new-tokens", type=int, default=2048
    )
    parser.add_argument(
        "--inject-context", action="store_true"
    )
    parser.add_argument(
        "--force",
        action="store_true",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--quantize",
        choices=["none", "8bit", "4bit"],
        default="none",
    )
    parser.add_argument(
        "--qat",
        action="store_true",
    )


# generic ATC example that do not leak test data
_CALLSIGN_ONLY_EXAMPLE_TEMPLATES = [
    "{callsign} cleared to land runway one six right report reaching",
    "{callsign} contact tower on one one niner decimal seven",
    "{callsign} descend to flight level one one zero",
]
_WAYPOINT_EXAMPLE_TEMPLATES = [
    "proceed direct {waypoint} {callsign}",
    "{callsign} report reaching {waypoint}",
]


def _build_few_shot_examples(info: AirportInfo, n: int = 5) -> list[str]:
    if not info.callsigns:
        return []
    templates = _CALLSIGN_ONLY_EXAMPLE_TEMPLATES + (_WAYPOINT_EXAMPLE_TEMPLATES if info.waypoints else [])
    callsigns = itertools.cycle(c.text if c.text else c.nato for c in info.callsigns)
    waypoints = itertools.cycle(w.nato for w in info.waypoints) if info.waypoints else itertools.repeat("")
    return [
        template.format(callsign=next(callsigns), waypoint=next(waypoints))
        for template in itertools.islice(itertools.cycle(templates), n)
    ]


def _build_prompt(info: AirportInfo | None) -> str:
    parts = [TRANSCRIBE_PROMPT]
    instructions = list(_BASE_INSTRUCTIONS)

    if info is not None:
        parts.append(f"You are transcribing communications near {info.name} ({info.icao}).")

        examples = _build_few_shot_examples(info)
        if examples:
            parts.append(
                "Here are example transmissions from this airspace, showing the phraseology, "
                "callsigns and waypoints in use:\n" + "\n".join(f"- {ex}" for ex in examples)
            )

        if info.callsigns:
            parts.append("Known callsigns this session, spoken form:\n" + ", ".join(str(c) for c in info.callsigns))
        if info.waypoints:
            parts.append("Known waypoints/fixes this session, spoken form:\n" + ", ".join(str(w) for w in info.waypoints))

        if info.callsigns or info.waypoints:
            instructions.append(_CONTEXT_AWARE_INSTRUCTION)

    parts.append("Follow these instructions:\n" + "\n".join(f"* {i}" for i in instructions))
    return "\n\n".join(parts)


class GemmaTranscriber:
    def __init__(
        self,
        model_size: str,
        device: str,
        max_new_tokens: int,
        inject_context: bool,
        batch_size: int,
        quantize: str = "none",
        qat: bool = False,
    ):
        import torch
        from transformers import GenerationConfig, pipeline

        model_id = (MODEL_IDS_QAT if qat else MODEL_IDS)[model_size]
        self.model_name = model_id
        self.device = device
        self.sample_rate = SAMPLE_RATE
        self.inject_context = inject_context
        self.batch_size = batch_size

        if device == "cuda" and torch.cuda.get_device_capability()[0] < 8:
            dtype = torch.float16
        else:
            dtype = "auto"

        model_kwargs = {}
        if quantize != "none":
            if device != "cuda":
                print(
                    f"ERROR: --quantize {quantize} requires a CUDA device (bitsandbytes has no CPU "
                    "path here); drop --cpu or omit --quantize.",
                    file=sys.stderr,
                )
                sys.exit(1)
            from transformers import BitsAndBytesConfig

            compute_dtype = dtype if isinstance(dtype, torch.dtype) else torch.bfloat16
            model_kwargs["quantization_config"] = (
                BitsAndBytesConfig(load_in_8bit=True)
                if quantize == "8bit"
                else BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype
                )
            )

        quant_suffix = f" ({quantize} quantized)" if quantize != "none" else ""
        print(f"Loading Gemma '{model_id}' on {device}{quant_suffix}...")
        self._pipe = pipeline(
            task="any-to-any",
            model=model_id,
            device_map="cpu" if device == "cpu" else "auto",
            dtype=dtype,
            model_kwargs=model_kwargs,
        )
        config = GenerationConfig.from_pretrained(model_id)
        config.max_new_tokens = max_new_tokens
        self._gen_kwargs = dict(generation_config=config)

    def load_audio(self, path: str) -> np.ndarray:
        return load_audio(path, self.sample_rate)

    def _build_message(self, task: TranscriptionTask) -> dict:
        info = task.info if self.inject_context else None
        content = [
            {"type": "text", "text": _build_prompt(info)},
            {"type": "audio", "audio": task.audio_slice},
        ]
        return {"role": "user", "content": content}

    def _run_batch(self, batch: list[TranscriptionTask]) -> Iterator[TranscriptionResult]:
        import torch

        messages = [[self._build_message(task)] for task in batch]
        try:
            outputs = self._pipe(messages, return_full_text=False, generate_kwargs=self._gen_kwargs)
        except torch.cuda.OutOfMemoryError as e:
            raise TranscriberOOMError(str(e)) from e

        for task, item in zip(batch, outputs, strict=True):
            text = _extract_generated_text(item)
            hypothesis = _TRAILING_SPECIAL_TOKEN.sub("", text).strip()
            context_used = self.inject_context and task.info is not None
            yield TranscriptionResult(task=task, hypothesis=hypothesis, context_used=context_used)

    def transcribe_stream(self, tasks: Iterable[TranscriptionTask]) -> Iterator[TranscriptionResult]:
        batch: list[TranscriptionTask] = []
        for task in tasks:
            batch.append(task)
            if len(batch) >= self.batch_size:
                yield from self._run_batch(batch)
                batch = []
        if batch:
            yield from self._run_batch(batch)


def create_transcriber(args: argparse.Namespace) -> GemmaTranscriber:
    device = select_device(args.cpu)
    return GemmaTranscriber(
        args.model,
        device,
        args.max_new_tokens,
        args.inject_context,
        args.batch_size,
        args.quantize,
        args.qat,
    )
