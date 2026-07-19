from metrics.atco2_info import AirportInfo

MAX_CALLSIGNS_IN_PROMPT = 15
MAX_WAYPOINTS_IN_PROMPT = 8

PHRASEOLOGY_TERMS = ["ils approach", "climb to"]


def build_initial_prompt(info: AirportInfo) -> str:
    parts = ["Phraseology: " + ", ".join(PHRASEOLOGY_TERMS) + "."]
    parts.append(f"{info.name} ({info.icao}).")
    if info.callsigns:
        parts.append("Callsigns: " + ", ".join(str(c) for c in info.callsigns[:MAX_CALLSIGNS_IN_PROMPT]) + ".")
    if info.waypoints:
        parts.append("Waypoints: " + ", ".join(str(w) for w in info.waypoints[:MAX_WAYPOINTS_IN_PROMPT]) + ".")
    return " ".join(parts)
