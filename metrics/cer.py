from dataclasses import dataclass

import jiwer

from metrics.text import normalize_text


@dataclass
class CerResult:
    cer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    n_ref_chars: int


def compute_cer(reference: str, hypothesis: str) -> CerResult:
    out = jiwer.process_characters(normalize_text(reference), normalize_text(hypothesis))
    return CerResult(
        cer=out.cer,
        substitutions=out.substitutions,
        deletions=out.deletions,
        insertions=out.insertions,
        hits=out.hits,
        n_ref_chars=len(out.references[0]),
    )


@dataclass
class CerAccumulator:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    hits: int = 0

    def add(self, reference: str, hypothesis: str) -> CerResult:
        result = compute_cer(reference, hypothesis)
        self.substitutions += result.substitutions
        self.deletions += result.deletions
        self.insertions += result.insertions
        self.hits += result.hits
        return result

    @property
    def cer(self) -> float:
        n_ref = self.hits + self.substitutions + self.deletions
        if n_ref == 0:
            return float("nan")
        return (self.substitutions + self.deletions + self.insertions) / n_ref
