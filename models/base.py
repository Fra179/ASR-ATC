import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from metrics.atco2 import Segment
from metrics.atco2_info import AirportInfo

SAMPLE_RATE = 16000


class TranscriberOOMError(RuntimeError):
    """Raised when a backend runs out of accelerator memory mid-transcription."""
    def __init__(self, message: str):
        super().__init__(message)

@dataclass
class TranscriptionTask:
    wav_path: Path
    segment: Segment
    audio_slice: np.ndarray
    info: AirportInfo | None


@dataclass
class TranscriptionResult:
    task: TranscriptionTask
    hypothesis: str
    context_used: bool = False  # whether the backend actually injected AirportInfo into the prompt for this segment


def select_device(use_cpu: bool) -> str:
    if use_cpu:
        return "cpu"
    import torch

    if not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.", file=sys.stderr)
        return "cpu"
    return "cuda"


def load_audio(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode an audio file to mono float32 PCM in [-1, 1] via ffmpeg"""
    cmd = [
        "ffmpeg", "-nostdin", "-threads", "0", "-i", path,
        "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(sr), "-",
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to load audio: {e.stderr.decode()}") from e
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0
