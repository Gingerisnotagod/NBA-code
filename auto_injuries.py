"""
Automatic injury list from ESPN's public injury feed.

Every run pulls who is Out / Doubtful / Questionable / Day-To-Day, and turns
each into an Elo penalty:

    penalty = player's tier value  x  chance he sits

    status          chance he sits
    Out, Suspension      1.00
    Doubtful             0.75
    Questionable         0.50
    Day-To-Day           0.50
    Probable             0.10

A player's tier comes from player_tiers.csv (player,tier), using the same tier
words as injuries.csv (top5 top15 top30 top60 top120 bench, or a number).
Anyone not in player_tiers.csv counts as bench (10).

Your injuries.csv still works and WINS: if a player is in injuries.csv, his
automatic entry is ignored. To say "he's playing, ignore the feed", list him
in injuries.csv with a penalty of 0.

The feed is unofficial and could change or go down. If it fails, the run
carries on with injuries.csv alone and prints a warning.
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

import injuries as injuries_mod

FEED_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
TIERS_PATH = "player_tiers.csv"
DEFAULT_TIER = "bench"

STATUS_WEIGHT = {
    "out": 1.0,
    "suspension": 1.0,
    "suspended": 1.0,
    "doubtful": 0.75,
    "questionable": 0.5,
    "day-to-day": 0.5,
    "gtd": 0.5,
    "probable": 0.1,
}
STATUS_SHORT = {"out": "O", "suspension": "S", "suspended": "S", "doubtful": "D",
                "questionable": "Q", "day-to-day": "DTD", "gtd": "GTD", "probable": "P"}

TIERS_TEMPLATE = "# player,tier   (tier: top5 top15 top30 top60 top120 bench, or a number)\nplayer,tier\n"


def norm_name(name):
    """'Jimmy Butler III' / 'jimmy butler' -> 'jimmy butler'."""
    n = re.sub(r"[^a-z ]", "", str(name).lower().replace("-", " "))
    words = [w for w in n.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"}]
    return " ".join(words)


def fetch(url=FEED_URL, timeout=20):
    """Raw feed -> DataFrame: team, player, status."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0",
                                               "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    rows = []
    for team in payload.get("injuries", []):
        team_name = team.get("displayName", "")
        for inj in team.get("injuries", []):
            athlete = inj.get("athlete") or {}
            name = athlete.get("displayName") or " ".join(
                filter(None, [athlete.get("firstName"), athlete.get("lastName")]))
            status = inj.get("status") or ((inj.get("type") or {}).get("description")) or ""
            if name:
                rows.append({"team": team_name, "player": name, "status": status})
    return pd.DataFrame(rows, columns=["team", "player", "status"])


def load_tiers(path=TIERS_PATH):
    """player_tiers.csv -> {normalized name: Elo value}. Creates a template if missing."""
    path = Path(path)
    if not path.exists():
        path.write_text(TIERS_TEMPLATE)
        print(f"created empty {path}; add players and tiers there", file=sys.stderr)
    df = pd.read_csv(path, comment="#", dtype=str, skipinitialspace=True)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.dropna(subset=["player", "tier"])
    df = df[df.player.str.strip().str.lower() != "player"]      # stray header lines
    return {norm_name(p): injuries_mod._parse_penalty(t) for p, t in zip(df.player, df.tier)}


def load(known_teams, manual=None, tiers_path=TIERS_PATH):
    """
    Automatic injuries as a DataFrame shaped like injuries.load()'s
    (team, player, penalty, date), with manual entries taking priority.
    Returns the combined table.
    """
    try:
        feed = fetch()
    except Exception as exc:
        print(f"warning: automatic injuries unavailable ({exc}); using injuries.csv only",
              file=sys.stderr)
        return manual

    tiers = load_tiers(tiers_path)
    default_value = injuries_mod._parse_penalty(DEFAULT_TIER)

    feed["weight"] = feed.status.str.strip().str.lower().map(STATUS_WEIGHT)
    unknown = sorted(set(feed.status[feed.weight.isna()]))
    feed = feed.dropna(subset=["weight"])
    if unknown:
        print(f"note: ignored injury statuses {unknown}", file=sys.stderr)

    feed["team"], bad = injuries_mod._resolve_teams(feed.team, known_teams)
    feed = feed.dropna(subset=["team"])
    if bad:
        print(f"warning: injury feed teams not recognized: {bad}", file=sys.stderr)

    # manual list wins: drop any player who is also in injuries.csv
    if manual is not None and len(manual):
        manual_names = {norm_name(p) for p in manual.player}
        feed = feed[~feed.player.map(norm_name).isin(manual_names)]

    values = feed.player.map(lambda p: tiers.get(norm_name(p), default_value))
    auto = pd.DataFrame({
        "team": feed.team,
        "player": [f"{p} [{STATUS_SHORT.get(s.strip().lower(), s)}]"
                   for p, s in zip(feed.player, feed.status)],
        "penalty": (values * feed.weight).round(1),
        "date": pd.NaT,
    })
    auto = auto[auto.penalty > 0]

    combined = auto if manual is None or manual.empty else pd.concat([manual, auto], ignore_index=True)
    combined = combined[combined.penalty != 0].reset_index(drop=True)
    print(f"automatic injuries: {len(auto)} player(s) from ESPN"
          f"{'' if manual is None or manual.empty else f', plus {len(manual)} from injuries.csv'}")
    return combined