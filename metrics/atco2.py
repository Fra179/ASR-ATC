import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from metrics.jer import JargonItem
from metrics.text import normalize_text

_TAG_RE = re.compile(r"\[#(\w+)\](.*?)\[/#\1\]", re.DOTALL)


@dataclass
class Segment:
    start: float
    end: float
    speaker: str | None
    speaker_label: str | None
    reference: str
    entities: list[JargonItem]
    quality: dict[str, str | None]


def _normalize_words(words: list[str]) -> tuple[list[str], list[int]]:
    normalized: list[str] = []
    starts: list[int] = []
    for w in words:
        starts.append(len(normalized))
        normalized.extend(normalize_text(w).split())
    return normalized, starts


def _remap_span(start: int, end: int, starts: list[int], n_normalized: int) -> tuple[int, int]:
    new_start = starts[start] if start < len(starts) else n_normalized
    new_end = starts[end] if end < len(starts) else n_normalized
    return new_start, new_end


def parse_tagged_text(text: str) -> tuple[str, list[JargonItem]]:
    raw_words: list[str] = []
    raw_spans: list[tuple[str, int, int]] = []
    pos = 0
    for m in _TAG_RE.finditer(text):
        before = text[pos:m.start()]
        raw_words.extend(before.split())
        start_idx = len(raw_words)
        tag_type = m.group(1)
        content_words = m.group(2).split()
        raw_words.extend(content_words)
        end_idx = len(raw_words)
        raw_spans.append((tag_type, start_idx, end_idx))
        pos = m.end()
    raw_words.extend(text[pos:].split())

    normalized_words, starts = _normalize_words(raw_words)
    n_normalized = len(normalized_words)

    entities = [
        JargonItem(type=tag_type, start=new_start, end=new_end)
        for tag_type, start, end in raw_spans
        for new_start, new_end in [_remap_span(start, end, starts, n_normalized)]
    ]
    reference = " ".join(normalized_words)
    return reference, entities


def parse_atco2_xml(xml_string: str) -> list[Segment]:
    root = ET.fromstring(xml_string)
    segments = []
    for seg in root.findall("segment"):
        text = seg.findtext("text") or ""
        reference, entities = parse_tagged_text(text)
        tags = seg.find("tags")
        quality = {child.tag: child.text for child in tags} if tags is not None else {}
        segments.append(
            Segment(
                start=float(seg.findtext("start", "0")),
                end=float(seg.findtext("end", "0")),
                speaker=seg.findtext("speaker"),
                speaker_label=seg.findtext("speaker_label"),
                reference=reference,
                entities=entities,
                quality=quality,
            )
        )
    return segments


def parse_atco2_xml_file(path: str) -> list[Segment]:
    with open(path, encoding="utf-8") as f:
        return parse_atco2_xml(f.read())
