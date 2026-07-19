from dataclasses import dataclass

import jiwer

from metrics.text import normalize_text


@dataclass
class WerResult:
    wer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    n_ref_words: int


def compute_wer(reference: str, hypothesis: str) -> WerResult:
    out = jiwer.process_words(normalize_text(reference), normalize_text(hypothesis))
    return WerResult(
        wer=out.wer,
        substitutions=out.substitutions,
        deletions=out.deletions,
        insertions=out.insertions,
        hits=out.hits,
        n_ref_words=len(out.references[0]),
    )


@dataclass
class WerAccumulator:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    hits: int = 0

    def add(self, reference: str, hypothesis: str) -> WerResult:
        result = compute_wer(reference, hypothesis)
        self.substitutions += result.substitutions
        self.deletions += result.deletions
        self.insertions += result.insertions
        self.hits += result.hits
        return result

    @property
    def wer(self) -> float:
        n_ref = self.hits + self.substitutions + self.deletions
        if n_ref == 0:
            return float("nan")
        return (self.substitutions + self.deletions + self.insertions) / n_ref
