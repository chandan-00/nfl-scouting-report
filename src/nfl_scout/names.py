"""Team-name check: flag names that aren't how any NFL team is called.

Deterministic (no LLM), so it runs on analyst prose, final reports and saved runs alike. It flags
two kinds of names, found in the saved reports:
- a state used in place of a team's city ("Indiana" for Indianapolis). States that are a team's
  official name (Arizona, Carolina, Minnesota, Tennessee, Washington) are fine.
- a team's former name or city ("Oakland", "Redskins").

Near-miss spellings are not flagged: across ~450 saved reports an edit-distance check found only
player names ("Charles" vs Chargers, "Settle" vs Seattle).
"""

from __future__ import annotations

import re

TEAM_NAMES = {
    "ARI": "Arizona Cardinals",
    "ATL": "Atlanta Falcons",
    "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills",
    "CAR": "Carolina Panthers",
    "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals",
    "CLE": "Cleveland Browns",
    "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos",
    "DET": "Detroit Lions",
    "GB": "Green Bay Packers",
    "HOU": "Houston Texans",
    "IND": "Indianapolis Colts",
    "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs",
    "LA": "Los Angeles Rams",
    "LAR": "Los Angeles Rams",
    "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders",
    "MIA": "Miami Dolphins",
    "MIN": "Minnesota Vikings",
    "NE": "New England Patriots",
    "NO": "New Orleans Saints",
    "NYG": "New York Giants",
    "NYJ": "New York Jets",
    "PHI": "Philadelphia Eagles",
    "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks",
    "SF": "San Francisco 49ers",
    "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans",
    "WAS": "Washington Commanders",
}

# Wrong name -> what to write instead.
STATES = {
    "Indiana": "Indianapolis",
    "Texas": "Houston or Dallas",
    "Florida": "Miami, Tampa Bay or Jacksonville",
    "Ohio": "Cincinnati or Cleveland",
    "California": "San Francisco or Los Angeles",
    "Missouri": "Kansas City",
    "Massachusetts": "New England",
    "Wisconsin": "Green Bay",
    "Maryland": "Baltimore",
    "Louisiana": "New Orleans",
    "Colorado": "Denver",
    "Georgia": "Atlanta",
    "Pennsylvania": "Philadelphia or Pittsburgh",
    "Michigan": "Detroit",
    "Nevada": "Las Vegas",
    "Illinois": "Chicago",
}
FORMER = {
    "Oakland": "Las Vegas",
    "San Diego": "Los Angeles (Chargers)",
    "St. Louis": "Los Angeles (Rams)",
    "Redskins": "Commanders",
    "Football Team": "Commanders",
}
# "Ohio State", "Texas A&M", "Georgia Tech": colleges, not teams.
_COLLEGE = r"(?!\s+(?:State|Tech|A&M)\b)"


def team_name_problems(text: str) -> list[str]:
    """One message per wrong name in the text, in a fixed order."""
    problems = []
    for wrong, right in STATES.items():
        if re.search(rf"\b{re.escape(wrong)}\b{_COLLEGE}", text):
            problems.append(f'"{wrong}" is a state, not a team name: write {right}')
    for wrong, right in FORMER.items():
        if re.search(rf"\b{re.escape(wrong)}\b", text):
            problems.append(f'"{wrong}" is a former team name: write {right}')
    return problems


# --- Venue -------------------------------------------------------------------------------------
# The eval's titles had the venue backwards in about a third of the reports that named one
# ("Green Bay at Dallas" for a game at Green Bay). "A at B", "A @ B" and "A visits B" put the game
# at B; "A hosts B" puts it at A.
_AT = r"\s+(?:at|@|visits?|travels?\s+to)\s+(?:the\s+)?"
_HOSTS = r"\s+(?:hosts?|welcomes?)\s+(?:the\s+)?"


def _names(abbr: str) -> list[str]:
    """Ways to name a team: abbreviation, full name, city, nickname (longest first)."""
    full = TEAM_NAMES[abbr]
    nick = full.split()[-1]
    city = full[: -len(nick)].strip()
    codes = {"LA", "LAR"} if abbr in ("LA", "LAR") else {abbr}
    return sorted({*codes, full, city, nick}, key=len, reverse=True)


def _team_pattern(abbr: str) -> str:
    # Codes match in capitals only: "NO" is the Saints, "no" is a word.
    names = [f"(?-i:{n})" if n.isupper() else re.escape(n) for n in _names(abbr)]
    return "(?:" + "|".join(rf"\b{n}\b" for n in names) + ")"


def venue_problems(text: str, home: str, away: str) -> list[str]:
    """One message per phrase that puts the game at the away team's stadium."""
    h, a = _team_pattern(home), _team_pattern(away)
    wrong = [
        rf"{h}{_AT}{a}",  # "HOU at IND": the game is at IND
        rf"{a}{_HOSTS}{h}",  # "IND hosts HOU"
    ]
    right = f"{away} at {home}"
    return [
        f'"{m.group(0)}" puts the game at the wrong stadium: it is {right}'
        for pattern in wrong
        for m in re.finditer(pattern, text, re.I)
    ]


# --- Player names ------------------------------------------------------------------------------
# Play-by-play names players "K.Shakir", and analysts have guessed the first name from the initial
# ("Keiland Shakir", "Dalton Moore" for DJ Moore). A "First Last" in the report whose surname
# belongs to a player in the report's tool results must use that player's first name.
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
# Capitalized words that can sit before a surname without being a first name.
_NOT_FIRST = {
    *"QB RB WR TE FB OL OT OG C LT LG RT RG DL DE DT NT LB ILB OLB MLB CB S FS SS DB K P LS KR PR "
    "EDGE".split(),
    *"Then And But With While Both When Behind After Before Expect Watch If Only Also So Even "
    "Like Where Against Without Including Plus Unlike Through Since The Than That This For From "
    "To On In At By Of Or Nor Yet Meanwhile However Still Once Neither Either".split(),
    # Coaching imperatives that start sentences ("Confirm Tate's status").
    *"Confirm Check Keep Treat Track Force Get Losing Take Make Use Limit Stop Attack Test Target "
    "Contain Play Plan Account Chip Bracket Shade Spy Double Mix Press Rotate Disguise".split(),
}


def _first_last(full: str) -> tuple[str, str]:
    words = [w for w in full.split() if w.lower().strip(".") not in _SUFFIXES]
    return words[0], words[-1]


def _norm(first: str) -> str:
    return first.replace(".", "").lower()


def player_name_problems(text: str, players: list[str]) -> list[str]:
    """One message per "First Last" whose surname is a known player's and whose first name has
    one of their initials but is none of their names. Short forms pass ("Ken" for Kenneth, "AJ"
    for A.J.). Requiring the initial follows how the error happens (an analyst expanding
    "K.Shakir") and skips capitalized verbs ("Losing Brown")."""
    by_last: dict[str, list[str]] = {}
    for full in players:
        by_last.setdefault(_first_last(full)[1], []).append(full)
    problems = []
    for last, fulls in by_last.items():
        firsts = [_norm(_first_last(f)[0]) for f in fulls]
        # Initials ("A.J.") or a word with no period, so a sentence end ("Questionable. Spears")
        # never reads as a first name.
        first = r"(?:[A-Z]\.){1,3}|[A-Z][A-Za-z'-]*"
        for m in re.finditer(rf"(?<![\w.])({first})[ \t]+{re.escape(last)}\b", text):
            word = m.group(1)
            if word.endswith("'s"):  # a possessive: "Tennessee's Pollard"
                continue
            n = _norm(word)
            if word in _NOT_FIRST or not n or not any(f.startswith(n[0]) for f in firsts):
                continue
            if any(n == f or n.startswith(f) or f.startswith(n) for f in firsts):
                continue
            msg = f'"{word} {last}" is not a player in this report\'s data: write ' + " or ".join(
                fulls
            )
            if msg not in problems:
                problems.append(msg)
    return problems


def players_in_results(results: list[dict | None]) -> list[str]:
    """Full player names in tool results: `full_name` fields, and `player` fields that are
    already full names (the injury report's "A.J. Brown"), sorted."""
    names = set()

    def add(item: dict) -> None:
        if item.get("full_name"):
            names.add(item["full_name"])
        elif " " in str(item.get("player") or ""):
            names.add(item["player"])

    for result in results:
        if not result:
            continue
        value = result.get("value")
        for item in value if isinstance(value, list) else []:
            if isinstance(item, dict):
                add(item)
        player = (result.get("query_meta") or {}).get("player")
        if isinstance(player, dict):
            add(player)
    return sorted(names)
