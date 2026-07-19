"""Run an ASR model over the ATCO2 dataset and report WER/CER/JER/Background metrics.

Expects two parallel directory trees keyed by matching filenames:
  --dataset-dir     audio (.wav) + plain-text .xml, e.g. dataset/ATCO2-ASRdataset-v1_beta/DATA
  --annotations-dir jargon-tagged .xml with [#callsign]/[#command]/[#value] markers, e.g. dataset/xml

(In the ATCO2 v1 beta release these are two separate folders with identical
segment text/tags/timestamps — the DATA folder's .xml lacks the jargon
markers needed for JER, so annotations are read from the tagged folder
instead, matched to each .wav by filename stem.)

Model family is selected via subcommand, e.g.:
  uv run main.py whisper --model small --cpu
"""

import argparse
import json
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from metrics.atco2 import Segment, parse_atco2_xml_file
from metrics.atco2_info import parse_atco2_info_file
from metrics.cer import CerAccumulator
from metrics.jer import JerAccumulator, compute_jer
from metrics.wer import WerAccumulator
from models import gemma as gemma_backend
from models import whisper as whisper_backend
from models import whisper_atco as whisper_atco_backend
from models.base import TranscriberOOMError, TranscriptionTask

MODEL_BACKENDS = {
    "whisper": whisper_backend,
    "whisper-atco": whisper_atco_backend,
    "gemma": gemma_backend,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset/ATCO2-ASRdataset-v1_beta/DATA"),
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=Path("dataset/xml"),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--count-internal-insertions",
        action="store_true",
    )
    parser.add_argument("--output", type=Path, default=None)

    subparsers = parser.add_subparsers(dest="model_family", required=True, help="ASR model family to run")
    for name, backend in MODEL_BACKENDS.items():
        sub = subparsers.add_parser(name, help=f"Run the {name} backend")
        backend.add_arguments(sub)

    return parser.parse_args()


def find_pairs(dataset_dir: Path, annotations_dir: Path, limit: int | None) -> list[tuple[Path, Path]]:
    wavs = sorted(dataset_dir.glob("*.wav"))
    if not wavs:
        print(f"ERROR: no .wav files found in {dataset_dir}", file=sys.stderr)
        sys.exit(1)

    pairs = []
    for wav in wavs:
        xml_path = annotations_dir / f"{wav.stem}.xml"
        if xml_path.exists():
            pairs.append((wav, xml_path))
        else:
            print(f"WARNING: no annotation file for {wav.name} in {annotations_dir}, skipping.", file=sys.stderr)

    return pairs[:limit] if limit is not None else pairs


def build_segment_list(pairs: list[tuple[Path, Path]]) -> list[tuple[Path, Segment]]:
    """Flatten (wav, xml) pairs into (wav, segment) tuples so the total segment
    count is known upfront and tqdm can show a real percentage/ETA."""
    flat = []
    for wav_path, xml_path in pairs:
        for seg in parse_atco2_xml_file(str(xml_path)):
            flat.append((wav_path, seg))
    return flat


def passes_quality_filter(quality: dict[str, str | None]) -> bool:
    """Per the ATCO2 readme: skip a segment if its transcript isn't trusted or is non-English.

    correct_tagging is deliberately NOT filtered on here: in the v1 beta
    corpus 875/877 segments have correct_tagging=0, so excluding them would
    gut the entity-level (JER) evaluation entirely (jer.md §12.3).
    """
    return quality.get("correct_transcript") == "1" and quality.get("non_english") == "0"


@dataclass
class RunStats:
    n_segments_total: int = 0
    n_segments_skipped_quality: int = 0
    n_segments_used: int = 0
    total_audio_seconds: float = 0.0


def generate_tasks(
    flat_segments: list[tuple[Path, Segment]], transcriber, progress: tqdm, stats: RunStats
) -> Iterator[TranscriptionTask]:
    """Yields one TranscriptionTask per segment that passes the quality/empty-audio filters.

    The progress bar is ticked once per segment here -- whether it's skipped immediately or
    queued as a task -- rather than when a result comes back, since a batching transcriber
    (see models/gemma.py) may pull several tasks from this generator
    before it has produced a single result. Total is fixed upfront (len(flat_segments)), so
    the bar's percentage/ETA stay meaningful regardless of the transcriber's own batching
    cadence on the output side.
    """
    current_wav_path: Path | None = None
    audio = None
    info = None
    for wav_path, seg in flat_segments:
        if wav_path != current_wav_path:
            audio = transcriber.load_audio(str(wav_path))
            info_path = wav_path.with_suffix(".info")
            info = parse_atco2_info_file(str(info_path)) if info_path.exists() else None
            current_wav_path = wav_path
            progress.set_postfix_str(wav_path.name, refresh=False)

        stats.n_segments_total += 1
        if not passes_quality_filter(seg.quality):
            stats.n_segments_skipped_quality += 1
            progress.update(1)
            continue
        if not seg.reference.strip():
            progress.update(1)
            continue

        assert audio is not None  # set on the first iteration, since current_wav_path starts as None
        start_sample = int(seg.start * transcriber.sample_rate)
        end_sample = int(seg.end * transcriber.sample_rate)
        audio_slice = audio[start_sample:end_sample]
        if audio_slice.size == 0:
            progress.update(1)
            continue

        yield TranscriptionTask(wav_path=wav_path, segment=seg, audio_slice=audio_slice, info=info)


def main() -> None:
    args = parse_args()
    backend = MODEL_BACKENDS[args.model_family]
    transcriber = backend.create_transcriber(args)

    pairs = find_pairs(args.dataset_dir, args.annotations_dir, args.limit)
    flat_segments = build_segment_list(pairs)
    print(f"Found {len(pairs)} audio/annotation pairs in {args.dataset_dir}, {len(flat_segments)} segments total")

    wer_acc = WerAccumulator()
    cer_acc = CerAccumulator()
    jer_acc = JerAccumulator()
    stats = RunStats()
    per_segment_results = []

    start_time = time.time()
    progress = tqdm(total=len(flat_segments), desc="segments", unit="seg")
    tasks = generate_tasks(flat_segments, transcriber, progress, stats)

    try:
        for result in transcriber.transcribe_stream(tasks):
            seg = result.task.segment
            hypothesis = result.hypothesis

            wer_result = wer_acc.add(seg.reference, hypothesis)
            cer_result = cer_acc.add(seg.reference, hypothesis)
            jer_result = compute_jer(
                seg.reference, hypothesis, seg.entities,
                count_internal_insertions_as_errors=args.count_internal_insertions,
            )
            jer_acc.add(jer_result)

            stats.n_segments_used += 1
            stats.total_audio_seconds += seg.end - seg.start
            per_segment_results.append({
                "file": result.task.wav_path.name,
                "start": seg.start,
                "end": seg.end,
                "reference": seg.reference,
                "hypothesis": hypothesis,
                "context_injected": result.context_used,
                "wer": wer_result.wer,
                "cer": cer_result.cer,
                "jer": jer_result.jer,
                "n_jargon_items": jer_result.n_items,
                "n_jargon_items_failed": jer_result.n_failed_items,
            })
            progress.set_postfix(wer=f"{wer_acc.wer * 100:.1f}%", jer=f"{jer_acc.jer * 100:.1f}%", refresh=False)
            progress.update(1)
    except TranscriberOOMError:
        progress.close()
        print(
            "ERROR: out of memory while transcribing. Try a smaller model, a smaller "
            "--batch-size (Gemma), or --cpu.",
            file=sys.stderr,
        )
        sys.exit(1)

    progress.close()
    elapsed = time.time() - start_time

    summary = {
        "model": transcriber.model_name,
        "device": transcriber.device,
        "n_files": len(pairs),
        "n_segments_total": stats.n_segments_total,
        "n_segments_used": stats.n_segments_used,
        "n_segments_skipped_quality": stats.n_segments_skipped_quality,
        "wer": wer_acc.wer,
        "cer": cer_acc.cer,
        "jer": jer_acc.jer,
        "per_type_jer": jer_acc.per_type_jer,
        "background_wer": jer_acc.background_wer,
        "background_cer": jer_acc.background_cer,
        "elapsed_seconds": elapsed,
        "audio_seconds_processed": stats.total_audio_seconds,
        "real_time_factor": (stats.total_audio_seconds / elapsed) if elapsed else float("nan"),
    }
    print_report(summary)

    if args.output:
        with open(args.output, "w") as f:
            json.dump({"summary": summary, "segments": per_segment_results}, f, indent=2)
        print(f"\nDetailed results written to {args.output}")


def print_report(summary: dict) -> None:
    def pct(x: float) -> str:
        return "n/a" if x != x else f"{x * 100:.2f}%"  # x != x checks for NaN

    print("\n=== ASR Evaluation Report ===")
    print(f"Model: {summary['model']}   Device: {summary['device']}")
    print(
        f"Files: {summary['n_files']}   Segments used: {summary['n_segments_used']}/"
        f"{summary['n_segments_total']} (skipped {summary['n_segments_skipped_quality']} on quality flags)"
    )
    print(f"WER: {pct(summary['wer'])}")
    print(f"CER: {pct(summary['cer'])}")
    print(f"JER: {pct(summary['jer'])}")
    for t, v in summary["per_type_jer"].items():
        print(f"  - {t}: {pct(v)}")
    print(f"Background WER: {pct(summary['background_wer'])}")
    print(f"Background CER: {pct(summary['background_cer'])}")
    print(
        f"Real-time factor: {summary['real_time_factor']:.2f}x "
        f"({summary['audio_seconds_processed']:.1f}s audio in {summary['elapsed_seconds']:.1f}s)"
    )


if __name__ == "__main__":
    main()
