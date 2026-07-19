from dataclasses import dataclass

from jiwer.process import AlignmentChunk


@dataclass(frozen=True)
class ErrorCounts:
    substitutions: int
    deletions: int
    insertions: int

    @property
    def total(self) -> int:
        return self.substitutions + self.deletions + self.insertions


def word_error_flags(alignment: list[AlignmentChunk], n_ref: int) -> list[bool]:
    flags = [False] * n_ref
    for chunk in alignment:
        if chunk.type in ("substitute", "delete"):
            for i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                flags[i] = True
    return flags


def insertion_positions(alignment: list[AlignmentChunk]) -> list[int]:
    return [chunk.ref_start_idx for chunk in alignment if chunk.type == "insert"]


def split_background_errors(
    alignment: list[AlignmentChunk],
    spans: list[tuple[int, int]],
) -> tuple[ErrorCounts, ErrorCounts]:
    covered: set[int] = set()
    for start, end in spans:
        covered.update(range(start, end))

    jargon_s = jargon_d = bg_s = bg_d = 0
    for chunk in alignment:
        if chunk.type == "substitute":
            for i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                if i in covered:
                    jargon_s += 1
                else:
                    bg_s += 1
        elif chunk.type == "delete":
            for i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                if i in covered:
                    jargon_d += 1
                else:
                    bg_d += 1

    jargon_i = bg_i = 0
    for p in insertion_positions(alignment):
        if any(start < p < end for start, end in spans):
            jargon_i += 1
        else:
            bg_i += 1

    return (
        ErrorCounts(jargon_s, jargon_d, jargon_i),
        ErrorCounts(bg_s, bg_d, bg_i),
    )


def word_spans_to_char_spans(words: list[str], spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Map word-index [start, end) spans to character-index spans in `" ".join(words)`."""
    offsets = []
    pos = 0
    for w in words:
        offsets.append(pos)
        pos += len(w) + 1  # +1 for the single-space separator jiwer/normalize_text use

    char_spans = []
    for start, end in spans:
        if end <= start:
            continue
        char_start = offsets[start]
        char_end = offsets[end - 1] + len(words[end - 1])
        char_spans.append((char_start, char_end))
    return char_spans
