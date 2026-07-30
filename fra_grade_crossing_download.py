#!/usr/bin/env python3
"""
Download FRA highway-rail grade crossing CRASH-level data (Form 6180.57) and
join it to the current National Crossing Inventory (Form 6180.71), so that every
crash row carries the crossing metadata you want:
    - traffic-control / warning device
    - total daily trains
    - AADT (average annual daily traffic / daily vehicle count)
    - geolocation (latitude / longitude)
    - state, city, county, street

Data source: USDOT open-data portal (Socrata). No API key required.

    Accident data      (Form 57, human-readable): 7wn6-i5b9
    Crossing inventory (Form 71, current):        m2f8-22s6

The two datasets are joined on the 7-character USDOT Crossing Inventory Number
(e.g. "013085M"). IDs are treated as STRINGS so leading zeros are preserved.

Usage
-----
    pip install pandas requests
    python fra_grade_crossing_download.py                 # full national file
    python fra_grade_crossing_download.py --state CA      # one state only
    python fra_grade_crossing_download.py --refresh       # re-download raw files
    python fra_grade_crossing_download.py --outdir ./data # where to put files

Output
------
    <outdir>/fra_grade_crossing_crashes_enriched.csv
"""

import argparse
import csv
import os
import subprocess
import sys

try:
    import pandas as pd
except ModuleNotFoundError:  # pragma: no cover - exercised in this environment
    pd = None

try:
    import requests
except ModuleNotFoundError:  # pragma: no cover - exercised in this environment
    requests = None

# --- Dataset identifiers on data.transportation.gov ------------------------
ACCIDENT_ID = "7wn6-i5b9"   # Highway-Rail Grade Crossing Accident Data (Form 57)
INVENTORY_ID = "m2f8-22s6"  # Crossing Inventory Data (Form 71) - Current

# The rows.csv?accessType=DOWNLOAD endpoint streams the ENTIRE dataset as CSV
# with human-readable column headers -- no pagination, no token needed.
DL = "https://data.transportation.gov/api/views/{ds}/rows.csv?accessType=DOWNLOAD"


def download(ds_id, dest, refresh=False):
    """Stream a full Socrata dataset to a local CSV file."""
    if os.path.exists(dest) and not refresh:
        print(f"  using cached {dest}")
        return dest
    url = DL.format(ds=ds_id)
    print(f"  downloading {ds_id} -> {dest}")
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        if requests is not None:
            with requests.get(url, stream=True, timeout=120, headers=headers) as r:
                r.raise_for_status()
                with open(dest, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB chunks
                        if chunk:
                            fh.write(chunk)
        else:
            import urllib.request
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
    except Exception as exc:
        if os.path.exists(dest):
            os.remove(dest)
        print(f"    primary download failed ({exc}); retrying with curl")
        subprocess.run(
            ["curl", "-L", "-A", "Mozilla/5.0", "-o", dest, url],
            check=True,
        )
    mb = os.path.getsize(dest) / 1e6
    print(f"    done ({mb:.1f} MB)")
    return dest


def find_col(cols, *keywords, require_all=True):
    """Find the first column whose (lowercased) name matches the keywords.

    require_all=True  -> every keyword must appear in the name
    require_all=False -> any keyword may appear
    Returns the original column name, or None.
    """
    low = {c: c.lower() for c in cols}
    for c, name in low.items():
        hits = [k in name for k in keywords]
        if (all(hits) if require_all else any(hits)):
            return c
    return None


def find_all_cols(cols, keywords):
    """Return every column whose name contains ANY of the keywords."""
    out = []
    for c in cols:
        name = c.lower()
        if any(k in name for k in keywords):
            out.append(c)
    return out


def norm_id(series):
    """Normalize a crossing-ID column: string, stripped, uppercased."""
    if pd is None:
        return series
    return (series.astype(str)
                  .str.strip()
                  .str.upper()
                  .str.replace(r"\.0$", "", regex=True))  # kill stray float tails


def normalize_id_value(value):
    """Normalize a single crossing-ID value to a comparable string."""
    if value is None:
        return ""
    text = str(value).strip().upper()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def read_csv_rows(path):
    """Read a CSV into a list of rows plus the column order."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        columns = reader.fieldnames or []
        rows = []
        for row in reader:
            rows.append({col: (row.get(col, "") or "") for col in columns})
        return columns, rows


def write_csv_rows(path, fieldnames, rows):
    """Write rows to a CSV with the requested field order."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})


def run_pandas_flow(acc_path, inv_path, out_path, state_filter=None):
    """Use pandas when it is available."""
    acc = pd.read_csv(acc_path, dtype=str, low_memory=False)
    inv = pd.read_csv(inv_path, dtype=str, low_memory=False)
    print(f"   accidents: {len(acc):,} rows, {acc.shape[1]} cols")
    print(f"   inventory: {len(inv):,} rows, {inv.shape[1]} cols")

    acc_id = (find_col(acc.columns, "crossing", "id")
              or find_col(acc.columns, "gx", "id")
              or find_col(acc.columns, "grade", "crossing"))
    inv_id = (find_col(inv.columns, "crossing", "id")
              or find_col(inv.columns, "crossingid")
              or find_col(inv.columns, "us", "dot", require_all=False))
    if not acc_id or not inv_id:
        sys.exit(f"Could not auto-detect the crossing-ID column.\n"
                 f"  accident columns: {list(acc.columns)}\n"
                 f"  inventory columns: {list(inv.columns)}")
    print(f"   join key -> accidents['{acc_id}']  ==  inventory['{inv_id}']")

    acc["_join"] = norm_id(acc[acc_id])
    inv["_join"] = norm_id(inv[inv_id])

    keep_keywords = [
        "warning", "device",
        "train",
        "aadt", "vehicle", "traffic",
        "latitud", "longitud",
        "state", "city", "county", "street",
        "milepost", "whistle", "quiet",
    ]
    inv_keep = [inv_id] + find_all_cols(inv.columns, keep_keywords)
    inv_keep = list(dict.fromkeys(inv_keep))
    inv_small = inv[["_join"] + [c for c in inv_keep if c != inv_id]].copy()
    inv_small = inv_small.rename(
        columns={c: f"inv_{c}" for c in inv_small.columns if c != "_join"})
    print(f"   attaching {inv_small.shape[1]-1} inventory metadata columns")

    merged = acc.merge(inv_small, on="_join", how="left").drop(columns="_join")
    matched = merged[[c for c in merged.columns if c.startswith("inv_")][0]].notna().mean()
    print(f"   {matched:.1%} of crashes matched a current-inventory crossing")

    if state_filter:
        st = state_filter.strip().upper()
        state_col = (find_col(merged.columns, "state", "name")
                     or find_col(merged.columns, "state"))
        if state_col:
            before = len(merged)
            mask = merged[state_col].astype(str).str.upper().str.contains(st, na=False)
            merged = merged[mask]
            print(f"   filtered to state ~ '{st}': {before:,} -> {len(merged):,} rows "
                  f"(matched on column '{state_col}')")
        else:
            print("   (no state column found; skipping --state filter)")

    merged.to_csv(out_path, index=False)
    print(f"3) Wrote {len(merged):,} rows x {merged.shape[1]} cols -> {out_path}")


def run_csv_fallback(acc_path, inv_path, out_path, state_filter=None):
    """Fallback path that uses only the Python standard library."""
    acc_cols, acc_rows = read_csv_rows(acc_path)
    inv_cols, inv_rows = read_csv_rows(inv_path)
    print(f"   accidents: {len(acc_rows):,} rows, {len(acc_cols)} cols")
    print(f"   inventory: {len(inv_rows):,} rows, {len(inv_cols)} cols")

    acc_id = (find_col(acc_cols, "crossing", "id")
              or find_col(acc_cols, "gx", "id")
              or find_col(acc_cols, "grade", "crossing"))
    inv_id = (find_col(inv_cols, "crossing", "id")
              or find_col(inv_cols, "crossingid")
              or find_col(inv_cols, "us", "dot", require_all=False))
    if not acc_id or not inv_id:
        sys.exit(f"Could not auto-detect the crossing-ID column.\n"
                 f"  accident columns: {acc_cols}\n"
                 f"  inventory columns: {inv_cols}")
    print(f"   join key -> accidents['{acc_id}']  ==  inventory['{inv_id}']")

    inv_lookup = {}
    for inv_row in inv_rows:
        join_key = normalize_id_value(inv_row.get(inv_id, ""))
        if join_key and join_key not in inv_lookup:
            inv_lookup[join_key] = inv_row

    keep_keywords = [
        "warning", "device",
        "train",
        "aadt", "vehicle", "traffic",
        "latitud", "longitud",
        "state", "city", "county", "street",
        "milepost", "whistle", "quiet",
    ]
    inv_keep = [inv_id] + find_all_cols(inv_cols, keep_keywords)
    inv_keep = list(dict.fromkeys(inv_keep))
    inv_meta_cols = [c for c in inv_keep if c != inv_id]

    merged_rows = []
    for acc_row in acc_rows:
        merged_row = dict(acc_row)
        join_key = normalize_id_value(acc_row.get(acc_id, ""))
        inv_match = inv_lookup.get(join_key, {})
        for col in inv_meta_cols:
            merged_row[f"inv_{col}"] = inv_match.get(col, "")
        merged_rows.append(merged_row)

    inv_count = sum(1 for row in merged_rows if any((row.get(k, "") or "") != "" for k in row if k.startswith("inv_")))
    matched = inv_count / len(merged_rows) if merged_rows else 0.0
    print(f"   {matched:.1%} of crashes matched a current-inventory crossing")

    if state_filter:
        st = state_filter.strip().upper()
        fieldnames = list(merged_rows[0].keys()) if merged_rows else []
        state_col = (find_col(fieldnames, "state", "name") or find_col(fieldnames, "state"))
        if state_col:
            before = len(merged_rows)
            merged_rows = [
                row for row in merged_rows
                if str(row.get(state_col, "")).strip().upper().find(st) != -1
            ]
            print(f"   filtered to state ~ '{st}': {before:,} -> {len(merged_rows):,} rows "
                  f"(matched on column '{state_col}')")
        else:
            print("   (no state column found; skipping --state filter)")

    fieldnames = list(acc_cols) + [f"inv_{c}" for c in inv_meta_cols]
    write_csv_rows(out_path, fieldnames, merged_rows)
    print(f"3) Wrote {len(merged_rows):,} rows x {len(fieldnames)} cols -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=".", help="output directory")
    ap.add_argument("--refresh", action="store_true",
                    help="force re-download of the raw source files")
    ap.add_argument("--state", default=None,
                    help="optional 2-letter state code to keep (e.g. CA)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    acc_path = os.path.join(args.outdir, "fra_accidents_form57_raw.csv")
    inv_path = os.path.join(args.outdir, "fra_inventory_form71_raw.csv")
    out_path = os.path.join(args.outdir, "fra_grade_crossing_crashes_enriched.csv")

    print("1) Downloading source data (this can take a few minutes)...")
    download(ACCIDENT_ID, acc_path, args.refresh)
    download(INVENTORY_ID, inv_path, args.refresh)

    print("2) Loading source data...")
    if pd is not None:
        print("   using pandas")
        run_pandas_flow(acc_path, inv_path, out_path, state_filter=args.state)
    else:
        print("   pandas is unavailable; using built-in CSV fallback")
        run_csv_fallback(acc_path, inv_path, out_path, state_filter=args.state)


if __name__ == "__main__":
    main()
