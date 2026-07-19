from collections import defaultdict
from dataclasses import dataclass, field

import jiwer

from metrics.alignment import (
    insertion_positions,
    split_background_errors,
    word_error_flags,
    word_spans_to_char_spans,
)
from metrics.text import normalize_text


@dataclass(frozen=True)
class JargonItem:
    type: str  # "callsign" | "command" | "value"
    start: int  # inclusive, index into normalized reference word list
    end: int  # exclusive


@dataclass
class JerResult:
    jer: float
    n_items: int
    n_failed_items: int
    per_type_jer: dict[str, float]
    per_type_n_items: dict[str, int]
    per_type_n_failed: dict[str, int]
    item_results: list[dict]

    background_wer: float
    n_background_word_errors: int
    n_background_words: int

    background_cer: float
    n_background_char_errors: int
    n_background_chars: int

    overall_wer: float
    overall_cer: float


def compute_jer(
    reference: str,
    hypothesis: str,
    entities: list[JargonItem],
    count_internal_insertions_as_errors: bool = False,
) -> JerResult:
    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)

    word_out = jiwer.process_words(reference, hypothesis)
    alignment = word_out.alignments[0]
    ref_words = word_out.references[0]
    n_ref = len(ref_words)

    word_error = word_error_flags(alignment, n_ref)
    insert_positions = insertion_positions(alignment)

    item_correct: list[bool] = []
    item_results = []
    for ent in entities:
        span_word_error = any(word_error[ent.start:ent.end])
        span_internal_insertion = (
            any(ent.start < p < ent.end for p in insert_positions)
            if count_internal_insertions_as_errors
            else False
        )
        correct = not (span_word_error or span_internal_insertion)
        item_correct.append(correct)
        item_results.append({"type": ent.type, "start": ent.start, "end": ent.end, "correct": correct})

    n_items = len(entities)
    n_failed = sum(1 for c in item_correct if not c)
    jer = (n_failed / n_items) if n_items else float("nan")

    per_type_n_items: dict[str, int] = defaultdict(int)
    per_type_n_failed: dict[str, int] = defaultdict(int)
    for ent, correct in zip(entities, item_correct):
        per_type_n_items[ent.type] += 1
        if not correct:
            per_type_n_failed[ent.type] += 1
    per_type_jer = {t: per_type_n_failed[t] / n for t, n in per_type_n_items.items()}

    word_spans = [(e.start, e.end) for e in entities]
    _, bg_word_errors = split_background_errors(alignment, word_spans)
    jargon_word_positions = {i for s, e in word_spans for i in range(s, e)}
    n_background_words = n_ref - len(jargon_word_positions)
    background_wer = (
        (bg_word_errors.total / n_background_words) if n_background_words else float("nan")
    )

    char_out = jiwer.process_characters(reference, hypothesis)
    char_alignment = char_out.alignments[0]
    n_ref_chars = len(char_out.references[0])
    char_spans = word_spans_to_char_spans(ref_words, word_spans)
    _, bg_char_errors = split_background_errors(char_alignment, char_spans)
    jargon_char_positions = {i for s, e in char_spans for i in range(s, e)}
    n_background_chars = n_ref_chars - len(jargon_char_positions)
    background_cer = (
        (bg_char_errors.total / n_background_chars) if n_background_chars else float("nan")
    )

    return JerResult(
        jer=jer,
        n_items=n_items,
        n_failed_items=n_failed,
        per_type_jer=per_type_jer,
        per_type_n_items=dict(per_type_n_items),
        per_type_n_failed=dict(per_type_n_failed),
        item_results=item_results,
        background_wer=background_wer,
        n_background_word_errors=bg_word_errors.total,
        n_background_words=n_background_words,
        background_cer=background_cer,
        n_background_char_errors=bg_char_errors.total,
        n_background_chars=n_background_chars,
        overall_wer=word_out.wer,
        overall_cer=char_out.cer,
    )


@dataclass
class JerAccumulator:
    n_items: int = 0
    n_failed_items: int = 0
    per_type_n_items: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    per_type_n_failed: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    n_background_word_errors: int = 0
    n_background_words: int = 0
    n_background_char_errors: int = 0
    n_background_chars: int = 0

    def add(self, result: JerResult) -> None:
        self.n_items += result.n_items
        self.n_failed_items += result.n_failed_items
        for t, n in result.per_type_n_items.items():
            self.per_type_n_items[t] += n
        for t, n in result.per_type_n_failed.items():
            self.per_type_n_failed[t] += n

        self.n_background_word_errors += result.n_background_word_errors
        self.n_background_words += result.n_background_words
        self.n_background_char_errors += result.n_background_char_errors
        self.n_background_chars += result.n_background_chars

    @property
    def jer(self) -> float:
        return (self.n_failed_items / self.n_items) if self.n_items else float("nan")

    @property
    def per_type_jer(self) -> dict[str, float]:
        return {
            t: (self.per_type_n_failed[t] / n) if n else float("nan")
            for t, n in self.per_type_n_items.items()
        }

    @property
    def background_wer(self) -> float:
        return (
            (self.n_background_word_errors / self.n_background_words)
            if self.n_background_words
            else float("nan")
        )

    @property
    def background_cer(self) -> float:
        return (
            (self.n_background_char_errors / self.n_background_chars)
            if self.n_background_chars
            else float("nan")
        )
