#!/usr/bin/env python3
"""Fetch NYC events for a date window from four sources into one normalized file. Run on demand (no schedule).

    python3 fetch_events.py                       # today -> 2026-12-14
    python3 fetch_events.py --end 2026-12-20      # custom window end
    python3 fetch_events.py --sources ticketmaster,nyc_parks

Sources
  ticketmaster   Discovery API v2 (TICKETMASTER_API_KEY). Music, Sports, Arts & Theatre, Family.
  seatgeek       SeatGeek API (SEATGEEK_CLIENT_ID). Skipped with a note until the client ID is approved.
  nyc_parks      NYC Parks Public Events, upcoming 14 days (data.cityofnewyork.us w3wp-dpdi). No key.
  nyc_permitted  NYC Permitted Event Information (tvpp-9vvx), public event types only. No key.

Keys come from data_pipeline/../.env or the environment and are never printed.
Run from the pipeline's working folder (the one with data/raw and data/staging), like the other pipeline scripts:
    cd <pipeline folder> && python3 <SideQuest-ML>/data_pipeline/fetch_events.py
Writes data/raw/events/<fetch date>/<source>.json (raw) and data/events_normalized.jsonl (one row per event,
all sources) for stage_events.sql.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
# Like the rest of the pipeline, run from the pipeline's working folder (the one holding data/raw, data/staging).
RAW = Path("data") / "raw" / "events"
OUT = Path("data") / "events_normalized.jsonl"
NYC_LAT, NYC_LNG = 40.7128, -74.0060
UA = {"User-Agent": "sidequest-class-project/0.1"}

TM_SEGMENTS = {"Music": "KZFzniwnSyZfZ7v7nJ", "Sports": "KZFzniwnSyZfZ7v7nE",
               "Arts & Theatre": "KZFzniwnSyZfZ7v7na", "Family": "KZFzniwnSyZfZ7v7n1"}
TM_JUNK = re.compile(r"\b(parking|upgrade|voucher|suite|hospitality|gift card|add-?on|pre-?show|vip package|"
                     r"season ticket|membership|test event)\b", re.I)
PERMITTED_TYPES = {"Street Event", "Farmers Market", "Open Street Partner Event", "Plaza Partner Event",
                   "Plaza Event", "Parade", "Sidewalk Sale", "Block Party"}
PERMITTED_SPECIAL = re.compile(r"festival|fair\b|market|tree lighting|holiday|parade|concert|celebration|"
                               r"carnival|bazaar|movie night|film", re.I)


def load_env() -> dict:
    env = {}
    p = REPO / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            m = re.match(r"\s*([A-Z_]+)\s*=\s*(.*)$", line)
            if m:
                env[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    import os
    for k in ("TICKETMASTER_API_KEY", "SEATGEEK_CLIENT_ID"):
        env[k] = os.environ.get(k, env.get(k, ""))
    return env


def get_json(url: str, params: dict | None = None, tries: int = 5):
    full = url + ("?" + urllib.parse.urlencode(params) if params else "")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(full, headers=UA), timeout=40) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"HTTP {e.code} from {url}") from None    # never echo the query (it holds the key)
        except urllib.error.URLError:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"gave up on {url}")


# ------------------------------------------------------------------------------------------------ Ticketmaster
def fetch_ticketmaster(key: str, start: date, end: date) -> tuple[list, list]:
    raw, rows, calls = [], [], 0
    day = start
    while day <= end:
        for seg, seg_id in TM_SEGMENTS.items():
            page = 0
            while True:
                d = get_json("https://app.ticketmaster.com/discovery/v2/events.json", {
                    "apikey": key, "latlong": f"{NYC_LAT},{NYC_LNG}", "radius": 25, "unit": "miles",
                    "segmentId": seg_id, "size": 200, "page": page, "sort": "date,asc",
                    "localStartDateTime": f"{day}T00:00:00,{day}T23:59:59"})
                calls += 1
                time.sleep(0.22)                                   # stay under 5 requests/second
                events = (d.get("_embedded") or {}).get("events", [])
                raw += events
                for e in events:
                    r = tm_row(e)
                    if r:
                        rows.append(r)
                total = d.get("page", {}).get("totalPages", 1)
                if total * 200 > 1000 and page == 0:
                    print(f"  note: {seg} on {day} has {d['page']['totalElements']} events; only the first 1,000 are reachable")
                page += 1
                if page >= total or (page + 1) * 200 > 1000:
                    break
        day += timedelta(days=1)
    print(f"  ticketmaster: {calls} calls, {len(raw)} raw events, {len(rows)} kept")
    return raw, rows


def tm_row(e: dict) -> dict | None:
    st = e.get("dates", {}).get("start", {})
    status = e.get("dates", {}).get("status", {}).get("code", "")
    if not st.get("localDate") or not st.get("localTime") or st.get("dateTBD") or st.get("timeTBA"):
        return None
    if status in ("cancelled", "postponed", "offsale") or TM_JUNK.search(e.get("name", "")):
        return None
    venue = ((e.get("_embedded") or {}).get("venues") or [{}])[0]
    loc = venue.get("location") or {}
    cls = (e.get("classifications") or [{}])[0]
    pr = (e.get("priceRanges") or [{}])[0]
    imgs = [i for i in e.get("images", []) if i.get("ratio") == "16_9" and i.get("width", 0) <= 1100]
    img = max(imgs, key=lambda i: i.get("width", 0))["url"] if imgs else None
    addr = (venue.get("address") or {}).get("line1")
    return {"event_id": f"tm:{e['id']}", "source": "ticketmaster", "title": e.get("name"),
            "segment": (cls.get("segment") or {}).get("name"), "genre": (cls.get("genre") or {}).get("name"),
            "subgenre": (cls.get("subGenre") or {}).get("name"), "family": bool(cls.get("family")),
            "start_local": f"{st['localDate']}T{st['localTime']}", "end_local": None,
            "venue_name": venue.get("name"), "location_text": addr,
            "lat": float(loc["latitude"]) if loc.get("latitude") else None,
            "lng": float(loc["longitude"]) if loc.get("longitude") else None, "location_approximate": False,
            "borough_hint": None, "price_min": pr.get("min"), "price_max": pr.get("max"),
            "is_free": False, "url": e.get("url"), "image_url": img, "description": None, "categories": None}


# ------------------------------------------------------------------------------------------------ SeatGeek
def fetch_seatgeek(client_id: str, start: date, end: date) -> tuple[list, list]:
    raw, rows, page = [], [], 1
    while True:
        d = get_json("https://api.seatgeek.com/2/events", {
            "client_id": client_id, "lat": NYC_LAT, "lon": NYC_LNG, "range": "25mi", "per_page": 100, "page": page,
            "datetime_local.gte": f"{start}T00:00:00", "datetime_local.lte": f"{end}T23:59:59"})
        events = d.get("events", [])
        raw += events
        for e in events:
            v = e.get("venue") or {}
            loc = v.get("location") or {}
            stats = e.get("stats") or {}
            perf = (e.get("performers") or [{}])[0]
            if not e.get("datetime_local") or e.get("date_tbd") or e.get("time_tbd"):
                continue
            rows.append({"event_id": f"sg:{e['id']}", "source": "seatgeek", "title": e.get("title"),
                         "segment": e.get("type"), "genre": ((e.get("taxonomies") or [{}])[0]).get("name"),
                         "subgenre": None, "family": e.get("type") == "family",
                         "start_local": e["datetime_local"][:16], "end_local": None,
                         "venue_name": v.get("name"), "location_text": v.get("address"),
                         "lat": loc.get("lat"), "lng": loc.get("lon"), "location_approximate": False,
                         "borough_hint": None, "price_min": stats.get("lowest_price"),
                         "price_max": stats.get("highest_price"), "is_free": False, "url": e.get("url"),
                         "image_url": perf.get("image"), "description": None, "categories": None})
        meta = d.get("meta", {})
        if page * meta.get("per_page", 100) >= meta.get("total", 0) or not events:
            break
        page += 1
        time.sleep(0.3)
    print(f"  seatgeek: {page} calls, {len(rows)} kept")
    return raw, rows


# ------------------------------------------------------------------------------------------------ NYC Parks
def fetch_nyc_parks(start: date, end: date) -> tuple[list, list]:
    raw = get_json("https://data.cityofnewyork.us/resource/w3wp-dpdi.json", {"$limit": 5000})
    rows = []
    for e in raw:
        st = (e.get("starttime") or "")[:16]
        if not st or not (str(start) <= st[:10] <= str(end)):
            continue
        lat = lng = None
        m = re.match(r"\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)", e.get("coordinates") or "")
        if m:
            lat, lng = float(m.group(1)), float(m.group(2))
        text = f"{e.get('title', '')} {e.get('description', '')}"
        paid = bool(re.search(r"\$\s?\d", text)) and not re.search(r"\bfree\b", text, re.I)
        link = e.get("link") or {}
        rows.append({"event_id": f"parks:{e.get('guid')}", "source": "nyc_parks", "title": e.get("title"),
                     "segment": None, "genre": None, "subgenre": None,
                     "family": bool(re.search(r"kids|family|children|teens|toddler", e.get("categories", ""), re.I)),
                     "start_local": st, "end_local": (e.get("endtime") or "")[:16] or None,
                     "venue_name": e.get("parknames"), "location_text": e.get("location"),
                     "lat": lat, "lng": lng, "location_approximate": lat is None, "borough_hint": None,
                     "price_min": None, "price_max": None, "is_free": not paid,
                     "url": link.get("url") if isinstance(link, dict) else None, "image_url": None,
                     "description": (e.get("description") or "")[:400], "categories": e.get("categories")})
    print(f"  nyc_parks: {len(raw)} listed, {len(rows)} in window")
    return raw, rows


# ------------------------------------------------------------------------------------------------ NYC Permitted
def fetch_nyc_permitted(start: date, end: date) -> tuple[list, list]:
    where = f"start_date_time between '{start}T00:00:00' and '{end}T23:59:59'"
    raw = get_json("https://data.cityofnewyork.us/resource/tvpp-9vvx.json", {"$where": where, "$limit": 20000})
    rows = []
    for e in raw:
        typ, name = e.get("event_type", ""), e.get("event_name", "")
        if not (typ in PERMITTED_TYPES or (typ == "Special Event" and PERMITTED_SPECIAL.search(name))):
            continue
        rows.append({"event_id": f"permit:{e.get('event_id')}", "source": "nyc_permitted", "title": name,
                     "segment": typ, "genre": None, "subgenre": None, "family": False,
                     "start_local": (e.get("start_date_time") or "")[:16],
                     "end_local": (e.get("end_date_time") or "")[:16] or None,
                     "venue_name": (e.get("event_location") or "").split(":")[0].strip() or None,
                     "location_text": e.get("event_location"), "lat": None, "lng": None, "location_approximate": True,
                     "borough_hint": e.get("event_borough"), "price_min": None, "price_max": None, "is_free": True,
                     "url": None, "image_url": None, "description": None, "categories": typ})
    print(f"  nyc_permitted: {len(raw)} permits in window, {len(rows)} public events kept")
    return raw, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=str(date.today()))
    ap.add_argument("--end", default="2026-12-14")
    ap.add_argument("--sources", default="ticketmaster,seatgeek,nyc_parks,nyc_permitted")
    a = ap.parse_args()
    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    env = load_env()
    folder = RAW / str(date.today())
    folder.mkdir(parents=True, exist_ok=True)
    all_rows = []
    print(f"window {start} -> {end}")
    for src in [s.strip() for s in a.sources.split(",")]:
        if src == "ticketmaster":
            if not env.get("TICKETMASTER_API_KEY"):
                print("  ticketmaster: skipped (no TICKETMASTER_API_KEY)"); continue
            raw, rows = fetch_ticketmaster(env["TICKETMASTER_API_KEY"], start, end)
        elif src == "seatgeek":
            if not env.get("SEATGEEK_CLIENT_ID"):
                print("  seatgeek: skipped (no SEATGEEK_CLIENT_ID yet; add it to .env once approved)"); continue
            raw, rows = fetch_seatgeek(env["SEATGEEK_CLIENT_ID"], start, end)
        elif src == "nyc_parks":
            raw, rows = fetch_nyc_parks(start, end)
        elif src == "nyc_permitted":
            raw, rows = fetch_nyc_permitted(start, end)
        else:
            raise SystemExit(f"unknown source {src}")
        (folder / f"{src}.json").write_text(json.dumps(raw))
        all_rows += rows
    with OUT.open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    (Path("data") / "events_fetch_meta.json").write_text(json.dumps(
        {"fetched_at": datetime.now().isoformat(timespec="seconds"), "window_start": str(start),
         "window_end": str(end), "rows": len(all_rows)}, indent=2))
    print(f"wrote {OUT} ({len(all_rows)} events)")


if __name__ == "__main__":
    main()
