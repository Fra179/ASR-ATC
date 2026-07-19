import re
from dataclasses import dataclass

NATO_ALPHABET = {
    "A": "Alfa", "B": "Bravo", "C": "Charlie", "D": "Delta", "E": "Echo", "F": "Foxtrot",
    "G": "Golf", "H": "Hotel", "I": "India", "J": "Juliett", "K": "Kilo", "L": "Lima",
    "M": "Mike", "N": "November", "O": "Oscar", "P": "Papa", "Q": "Quebec", "R": "Romeo",
    "S": "Sierra", "T": "Tango", "U": "Uniform", "V": "Victor", "W": "Whiskey", "X": "Xray",
    "Y": "Yankee", "Z": "Zulu",
    "0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
    "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine",
}

_AIRPORT_RE = re.compile(r"^airport:\s*(\S+)\s*\((.+?)\)\s*$")


def spell_nato(code: str) -> str:
    """Letter/digit-by-letter NATO phonetic expansion, e.g. 'EZS93AV' -> 'Echo Zulu Sierra Nine Three Alfa Victor'."""
    return " ".join(NATO_ALPHABET[ch] for ch in code.upper() if ch in NATO_ALPHABET)


@dataclass
class Waypoint:
    code: str
    nato: str

    def __str__(self) -> str:
        # Raw alphanumeric code (e.g. "TIPRU") never appears spoken -- only its NATO spelling does.
        return self.nato


@dataclass
class Callsign:
    code: str
    text: str
    nato: str

    def __str__(self) -> str:
        # Raw alphanumeric code (e.g. "BLA131") never appears spoken -- prefer the natural spoken
        # form ("All Charter One Three One"), falling back to the NATO spelling when unavailable.
        return self.text if self.text else self.nato

@dataclass
class AirportInfo:
    icao: str
    name: str
    channel: str
    frequency: str
    waypoints: list[Waypoint]
    callsigns: list[Callsign]


def parse_atco2_info(text: str) -> AirportInfo:
    icao = name = channel = frequency = ""
    waypoints: list[Waypoint] = []
    callsigns: list[Callsign] = []

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("airport:"):
            m = _AIRPORT_RE.match(line)
            if m:
                icao, name = m.group(1), m.group(2)
        elif line.startswith("channel:"):
            channel = line.split(":", 1)[1].strip()
        elif line.startswith("frequency:"):
            frequency = line.split(":", 1)[1].strip()
        elif line.startswith("waypoints nearby:"):
            codes = line.split(":", 1)[1].split()
            waypoints = [Waypoint(code=c, nato=spell_nato(c)) for c in codes]
        elif line.startswith("callsigns nearby:"):
            i += 1
            while i < len(lines) and lines[i].strip():
                raw_line = lines[i].strip()
                if raw_line.upper() != "N/A":
                    if ":" in raw_line:
                        code, _, rest = raw_line.partition(":")
                        code = code.strip()
                        callsigns.append(Callsign(code=code, text=rest.strip(), nato=spell_nato(code)))
                    else:
                        # a handful of files list bare codes with no " : text" (no NATO source text available)
                        for code in raw_line.split():
                            callsigns.append(Callsign(code=code, text="", nato=spell_nato(code)))
                i += 1
            continue
        i += 1

    return AirportInfo(
        icao=icao,
        name=name,
        channel=channel,
        frequency=frequency,
        waypoints=waypoints,
        callsigns=callsigns,
    )


def parse_atco2_info_file(path: str) -> AirportInfo:
    with open(path, encoding="utf-8") as f:
        return parse_atco2_info(f.read())
