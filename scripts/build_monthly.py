"""
Build the monthly market report from data.json. No extra network calls.

Each full (after-close) run does two things:

  1. Saves a slim snapshot of every stock to monthly/snapshots/YYYY-MM.json.
     It is overwritten daily, so after the last session it holds the month-end
     close, short balance and margin balance.
  2. Compares it with the previous month's snapshot and writes the report to
     monthly/YYYY-MM.json, plus the month list in monthly/index.json.

Returns run from the previous month-end close to the latest close (not from the
first session of the month, which would drop that day's move). They are price
returns, adjusted for splits.

Usage:
    python scripts/build_monthly.py                      # normal daily run
    python scripts/build_monthly.py --data old.json --month 2026-11 --snapshot-only
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

JST = timezone(timedelta(hours=9))

SLIM_KEYS = ("price", "priceDate", "marketCapB", "sharesOutM", "pbr",
             "shortPct", "shortAsOf", "marginLongM", "marginShortM",
             "marginAsOf", "sector", "nameKo", "nameEn", "nameJp", "splits")

N_MOVERS = 10
N_SHORT = 10
N_CHANGE = 5
MAX_STALE_DAYS = 7          # ignore a stock whose last price is older than this
SUSPECT_RANGE = (-45, 90)   # % month move outside this = likely unadjusted split


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def dump(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1,
                               allow_nan=False), encoding="utf-8")


def prev_month(month: str) -> str:
    y, m = map(int, month.split("-"))
    return f"{y - 1}-12" if m == 1 else f"{y}-{m - 1:02d}"


def pct(new: float | None, old: float | None) -> float | None:
    return round((new / old - 1) * 100, 2) if new and old else None


# ──────────────────────────────────────────────────────────────────────────
# Snapshot
# ──────────────────────────────────────────────────────────────────────────
def make_snapshot(data: dict, month: str, existing: dict | None) -> dict:
    """Slim month snapshot. A stock that failed today keeps its earlier row."""
    stocks = dict((existing or {}).get("stocks", {}))
    for s in data["stocks"]:
        if not s.get("price"):
            continue
        row = {k: s.get(k) for k in SLIM_KEYS}
        if row["priceDate"] and row["priceDate"][:7] != month:
            continue                       # no session yet this month
        row["events"] = sorted({e["type"] for e in s.get("catalysts") or []
                                if e.get("date", "")[:7] == month})
        stocks[s["ticker"]] = row
    return {"month": month, "asOf": data["asOf"], "stocks": stocks}


# ──────────────────────────────────────────────────────────────────────────
# Split handling
# ──────────────────────────────────────────────────────────────────────────
def split_factor(cur: dict, base: dict) -> float:
    """New shares per old share between two snapshots (1.0 = no split)."""
    if cur.get("splits") is not None:
        factor = 1.0
        for day, ratio in cur["splits"]:
            if day > (base.get("priceDate") or ""):
                factor *= ratio
        return factor
    # Older snapshots have no split list: infer from the share count, and
    # require the price to have moved the other way.
    a, b = base.get("sharesOutM"), cur.get("sharesOutM")
    if a and b:
        ratio = b / a
        if ratio > 1.4 and cur["price"] / base["price"] < 0.8:
            return round(ratio * 2) / 2
        if ratio < 0.7 and cur["price"] / base["price"] > 1.25:
            return 1 / round(a / b)
    return 1.0


def rescale(base_qty: float, cur_qty: float, factor: float) -> float:
    """Put a base share quantity on today's share basis. Balance feeds switch to
    post-split shares a day or two late, so pick whichever basis fits better."""
    if factor == 1.0 or not cur_qty or not base_qty:
        return base_qty
    gap = lambda q: max(q / cur_qty, cur_qty / q)
    return min((base_qty * factor, base_qty), key=gap)


# ──────────────────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────────────────
def build_rows(cur: dict, base: dict) -> tuple[list[dict], list[dict]]:
    rows, skipped = [], []
    dates = [s["priceDate"] for s in cur["stocks"].values() if s.get("priceDate")]
    newest = max(dates) if dates else None
    for code, c in cur["stocks"].items():
        b = base["stocks"].get(code)
        if not b or not b.get("price"):
            skipped.append({"ticker": code, "reason": "no base price"})
            continue
        if newest and c.get("priceDate"):
            age = date.fromisoformat(newest) - date.fromisoformat(c["priceDate"])
            if age.days > MAX_STALE_DAYS:
                skipped.append({"ticker": code, "reason": "stale price"})
                continue
        f = split_factor(c, b)
        ret = pct(c["price"] * f, b["price"])
        if not SUSPECT_RANGE[0] < ret < SUSPECT_RANGE[1]:
            skipped.append({"ticker": code, "reason": f"suspect move {ret}%"})
            continue
        row = {"ticker": code, "sector": c["sector"], "ret": ret,
               "nameKo": c["nameKo"], "nameEn": c["nameEn"], "nameJp": c["nameJp"],
               "price": round(c["price"], 1), "baseCap": b.get("marketCapB"),
               "basePbr": b.get("pbr"), "events": c.get("events", []),
               "shortPct": c.get("shortPct"), "shortBase": b.get("shortPct")}
        if None not in (c.get("marginLongM"), b.get("marginLongM"),
                        c.get("marginShortM"), b.get("marginShortM")):
            p = c["price"] / 1000             # M shares × this = ¥B
            row.update(
                longB=c["marginLongM"] * p,
                longBaseB=rescale(b["marginLongM"], c["marginLongM"], f) * p,
                shortB=c["marginShortM"] * p,
                shortBaseB=rescale(b["marginShortM"], c["marginShortM"], f) * p)
        rows.append(row)
    return rows, skipped


def slim_row(r: dict, **extra) -> dict:
    keep = ("ticker", "nameKo", "nameEn", "nameJp", "sector", "ret", "events")
    return {**{k: r[k] for k in keep}, **extra}


def index_block(data: dict, month: str) -> list[dict]:
    """Month and year-to-date change from each index's own month-end closes."""
    out = []
    year_end = f"{int(month[:4]) - 1}-12"
    for idx in [*data.get("indices", []), data.get("fx")]:
        mc = (idx or {}).get("monthCloses") or {}
        if month not in mc:
            continue
        months = [m for m in sorted(mc) if m <= month]
        out.append({"symbol": idx["symbol"], "nameKo": idx["nameKo"],
                    "nameEn": idx["nameEn"], "value": mc[month],
                    "mtd": pct(mc[month], mc.get(prev_month(month))),
                    "ytd": pct(mc[month], mc.get(year_end)),
                    "trend": [mc[m] for m in months][-13:]})
    return out


def sector_block(rows: list[dict]) -> list[dict]:
    """Cap-weighted return per sector and its contribution to the universe."""
    groups = defaultdict(list)
    for r in rows:
        if r["baseCap"]:
            groups[r["sector"]].append(r)
    total = sum(r["baseCap"] for g in groups.values() for r in g)
    out = []
    for sector, g in groups.items():
        cap = sum(r["baseCap"] for r in g)
        gain = sum(r["baseCap"] * r["ret"] for r in g)
        out.append({"sector": sector, "count": len(g),
                    "ret": round(gain / cap, 2),
                    "contrib": round(gain / total, 2),
                    "weight": round(cap / total * 100, 1),
                    "advancers": sum(r["ret"] > 0 for r in g)})
    return sorted(out, key=lambda s: -s["ret"])


def breadth_block(rows: list[dict]) -> dict:
    rets = [r["ret"] for r in rows]
    capped = [r for r in rows if r["baseCap"]]
    by_pbr = sorted((r for r in rows if r["basePbr"]), key=lambda r: r["basePbr"])
    third = len(by_pbr) // 3
    total = sum(r["baseCap"] for r in capped)
    gain = sum(r["baseCap"] * r["ret"] for r in capped)
    lead = max(capped, key=lambda r: abs(r["baseCap"] * r["ret"]))
    lead_gain = lead["baseCap"] * lead["ret"]
    med = lambda g: round(statistics.median(r["ret"] for r in g), 2) if g else None
    return {"count": len(rows),
            "advancers": sum(x > 0 for x in rets),
            "decliners": sum(x < 0 for x in rets),
            "median": round(statistics.median(rets), 2),
            "capWeighted": round(gain / total, 2),
            # the single stock that moved the universe most, and the
            # universe's return without it
            "lead": slim_row(lead, contrib=round(lead_gain / total, 2)),
            "exLead": round((gain - lead_gain) / (total - lead["baseCap"]), 2),
            "lowPbrMedian": med(by_pbr[:third]),
            "highPbrMedian": med(by_pbr[-third:] if third else []),
            "lowPbrMax": round(by_pbr[third - 1]["basePbr"], 2) if third else None,
            "highPbrMin": round(by_pbr[-third]["basePbr"], 2) if third else None}


def short_block(rows: list[dict]) -> dict:
    held = sorted((r for r in rows if r["shortPct"]), key=lambda r: -r["shortPct"])
    both = [(r, round(r["shortPct"] - r["shortBase"], 2)) for r in held
            if r["shortBase"]]
    up = sorted((x for x in both if x[1] > 0), key=lambda x: -x[1])[:N_CHANGE]
    down = sorted((x for x in both if x[1] < 0), key=lambda x: x[1])[:N_CHANGE]
    row = lambda r, d=None: slim_row(r, pct=r["shortPct"], chg=d)
    chg = {r["ticker"]: d for r, d in both}
    return {"covered": len(held),
            "top": [row(r, chg.get(r["ticker"])) for r in held[:N_SHORT]],
            "up": [row(r, d) for r, d in up],
            "down": [row(r, d) for r, d in down]}


def margin_block(rows: list[dict], cur: dict, base: dict) -> dict | None:
    m = [r for r in rows if "longB" in r]
    if not m:
        return None
    tot = {k: sum(r[k] for r in m)
           for k in ("longB", "longBaseB", "shortB", "shortBaseB")}
    chg = sorted(m, key=lambda r: r["longB"] - r["longBaseB"])
    row = lambda r: slim_row(r, chgB=round(r["longB"] - r["longBaseB"], 1),
                             longB=round(r["longB"], 1),
                             chgPct=pct(r["longB"], r["longBaseB"]))
    as_of = lambda snap: Counter(
        s["marginAsOf"] for s in snap["stocks"].values() if s.get("marginAsOf")
    ).most_common(1)[0][0]
    return {"covered": len(m), "asOf": as_of(cur), "baseAsOf": as_of(base),
            "longB": round(tot["longB"]), "shortB": round(tot["shortB"]),
            "longChg": pct(tot["longB"], tot["longBaseB"]),
            "shortChg": pct(tot["shortB"], tot["shortBaseB"]),
            "ratio": round(tot["longB"] / tot["shortB"], 2),
            "ratioBase": round(tot["longBaseB"] / tot["shortBaseB"], 2),
            "up": [row(r) for r in reversed(chg[-N_CHANGE:])
                   if r["longB"] > r["longBaseB"]],
            "down": [row(r) for r in chg[:N_CHANGE]
                     if r["longB"] < r["longBaseB"]]}


def build_report(cur: dict, base: dict, indices: list[dict],
                 complete: bool) -> dict:
    rows, skipped = build_rows(cur, base)
    ranked = sorted(rows, key=lambda r: -r["ret"])
    mover = lambda r: slim_row(r, price=r["price"])
    dates = [s["priceDate"] for s in cur["stocks"].values() if s.get("priceDate")]
    return {"month": cur["month"], "baseMonth": base["month"],
            "priceDate": max(dates) if dates else None,
            "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "complete": complete, "indices": indices,
            "breadth": breadth_block(rows), "sectors": sector_block(rows),
            "gainers": [mover(r) for r in ranked[:N_MOVERS]],
            "losers": [mover(r) for r in ranked[::-1][:N_MOVERS]],
            "short": short_block(rows), "margin": margin_block(rows, cur, base),
            "skipped": skipped}


# ──────────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data.json")
    ap.add_argument("--dir", default="monthly")
    ap.add_argument("--month", help="Force YYYY-MM (for backfilling).")
    ap.add_argument("--snapshot-only", action="store_true")
    args = ap.parse_args()

    data, out = load(Path(args.data)), Path(args.dir)
    if not data:
        print(f"✗ {args.data} not found", file=sys.stderr)
        return 2

    # The month of the latest session, so a run on Jan 1 still belongs to Dec.
    dates = Counter(s["priceDate"] for s in data["stocks"] if s.get("priceDate"))
    month = args.month or (dates.most_common(1)[0][0][:7] if dates else None)
    if not month:
        print("✗ data.json has no priceDate; pass --month", file=sys.stderr)
        return 2

    snap_path = out / "snapshots" / f"{month}.json"
    cur = make_snapshot(data, month, load(snap_path))
    dump(snap_path, cur)
    print(f"✓ snapshot {month}: {len(cur['stocks'])} stocks")
    if args.snapshot_only:
        return 0

    prev = prev_month(month)
    base = load(out / "snapshots" / f"{prev}.json")
    if not base:
        print(f"⚠ no {prev} snapshot yet, report skipped")
        return 0

    path = out / f"{month}.json"
    indices = index_block(data, month) or (load(path) or {}).get("indices", [])
    complete = datetime.now(JST).strftime("%Y-%m") > month
    dump(path, build_report(cur, base, indices, complete))

    # Yahoo can publish the Nikkei's last close a day late, so refresh the
    # previous month's index figures once its final closes are known.
    old = load(out / f"{prev}.json")
    if old:
        fresh = {i["symbol"]: i for i in index_block(data, prev)}
        old["indices"] = [fresh.get(i["symbol"], i) for i in old["indices"]]
        old["complete"] = True
        dump(out / f"{prev}.json", old)

    months = sorted((p.stem for p in out.glob("????-??.json")), reverse=True)
    dump(out / "index.json", {"months": months})
    print(f"✓ report {month} (base {prev}); months: {', '.join(months)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
