#!/usr/bin/env python3
"""
Visualize FRA highway-rail grade crossing locations on an interactive US map,
overlaid on Google Maps tiles. Reads the enriched CSV produced by
fra_grade_crossing_download.py (one row per crash, with crossing metadata
attached) and writes a standalone .html map you can open in any browser.

Two view modes:
    markers  (default) - clustered pins; click a pin for crossing details
    heatmap            - density surface; better for the full national dataset

Base layers included (switch with the layer control, top-right):
    OpenStreetMap (default) | Google Roadmap | Google Satellite | Google Hybrid

NOTE on Google tiles: this pulls Google's raster map tiles for a quick visual
overlay. For anything public/production, use the official Google Maps
JavaScript API with your own API key to stay within Google's Terms of Service.
The OpenStreetMap base layer has no such restriction.

Usage
-----
    pip install folium pandas
    python fra_map_visualize.py
    python fra_map_visualize.py --mode heatmap
    python fra_map_visualize.py --state CA
    python fra_map_visualize.py --csv myfile.csv --out mymap.html --max-points 30000
"""

import argparse
import os
import sys

user_local_site = os.path.expanduser("~/.local/python314")
if os.path.isdir(user_local_site) and user_local_site not in sys.path:
    sys.path.insert(0, user_local_site)

import pandas as pd
import folium
from folium.plugins import MarkerCluster, HeatMap

# Google raster tile endpoints (lyrs: m=roadmap, s=satellite, y=hybrid, p=terrain)
GOOGLE_TILES = {
    "Google Roadmap":  "https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}",
    "Google Satellite": "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
    "Google Hybrid":   "https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
}


def find_col(cols, *keywords, require_all=True):
    """First column whose lowercased name matches the keyword(s)."""
    for c in cols:
        name = c.lower()
        hits = [k in name for k in keywords]
        if (all(hits) if require_all else any(hits)):
            return c
    return None


def build_popup(row, fields):
    """Assemble a small HTML table from whichever fields are present."""
    rows = []
    for label, col in fields.items():
        if col and col in row and pd.notna(row[col]) and str(row[col]).strip():
            rows.append(f"<tr><td style='color:#666'>{label}</td>"
                        f"<td style='padding-left:8px'><b>{row[col]}</b></td></tr>")
    if not rows:
        return None
    return folium.Popup("<table style='font:12px sans-serif'>"
                        + "".join(rows) + "</table>", max_width=320)


def normalize_text(value):
    """Collapse text to a comparable lowercase string without spaces/punctuation."""
    if value is None:
        return ""
    return "".join(str(value).strip().lower().split())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="fra_grade_crossing_crashes_enriched.csv",
                    help="input CSV (default: the enriched file from the downloader)")
    ap.add_argument("--out", default="fra_crossings_map.html", help="output HTML file")
    ap.add_argument("--mode", choices=["markers", "heatmap"], default="markers")
    ap.add_argument("--state", default=None, help="optional 2-letter state code (e.g. CA)")
    ap.add_argument("--max-points", type=int, default=25000,
                    help="cap plotted markers (random sample) to keep the map fast; "
                         "heatmap mode ignores this")
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        sys.exit(f"Input not found: {args.csv}\n"
                 f"Run fra_grade_crossing_download.py first, or pass --csv.")

    df = pd.read_csv(args.csv, dtype=str, low_memory=False)
    print(f"loaded {len(df):,} rows")

    # --- Locate lat / lon (prefer the inventory-sourced inv_ columns) --------
    lat_col = (find_col(df.columns, "inv_", "latitud", require_all=True)
               or find_col(df.columns, "latitud"))
    lon_col = (find_col(df.columns, "inv_", "longitud", require_all=True)
               or find_col(df.columns, "longitud"))
    if not lat_col or not lon_col:
        sys.exit(f"Could not find latitude/longitude columns.\ncolumns: {list(df.columns)}")
    print(f"coordinates -> lat='{lat_col}', lon='{lon_col}'")

    df["_lat"] = pd.to_numeric(df[lat_col], errors="coerce")
    df["_lon"] = pd.to_numeric(df[lon_col], errors="coerce")

    # Drop missing / obviously-bad coords (0,0 and out-of-range). Keeps AK & HI.
    before = len(df)
    df = df[df["_lat"].between(15, 72) & df["_lon"].between(-180, -65)]
    df = df[(df["_lat"] != 0) & (df["_lon"] != 0)]
    print(f"kept {len(df):,} rows with valid US coordinates (dropped {before-len(df):,})")

    # --- Optional state filter ----------------------------------------------
    if args.state:
        st = args.state.strip().upper()
        state_col = find_col(df.columns, "state")
        if state_col:
            df = df[df[state_col].astype(str).str.upper().str.contains(st, na=False)]
            print(f"filtered to state ~ '{st}': {len(df):,} rows")
        else:
            print("no state column found; skipping --state")

    # Prefer only rows where the crash and inventory location look like a real match.
    acc_state_col = (find_col(df.columns, "state", "name")
                     or find_col(df.columns, "state"))
    inv_state_col = (find_col(df.columns, "inv_", "state", "name")
                     or find_col(df.columns, "inv_", "state"))
    acc_city_col = (find_col(df.columns, "city", "name")
                   or find_col(df.columns, "city"))
    inv_city_col = (find_col(df.columns, "inv_", "city", "name")
                   or find_col(df.columns, "inv_", "city"))

    if acc_state_col and inv_state_col and acc_city_col and inv_city_col:
        before_loc = len(df)
        df = df[
            df[acc_state_col].fillna("").astype(str).apply(normalize_text)
            == df[inv_state_col].fillna("").astype(str).apply(normalize_text)
        ]
        df = df[
            df[acc_city_col].fillna("").astype(str).apply(normalize_text)
            == df[inv_city_col].fillna("").astype(str).apply(normalize_text)
        ]
        print(f"filtered to matching state/city rows: {before_loc:,} -> {len(df):,}")

    if df.empty:
        sys.exit("No points left to plot after filtering.")

    # --- Base map centered on the points ------------------------------------
    m = folium.Map(location=[df["_lat"].mean(), df["_lon"].mean()],
                   zoom_start=5, tiles="OpenStreetMap", control_scale=True)
    for name, url in GOOGLE_TILES.items():
        folium.TileLayer(tiles=url, attr="Google", name=name,
                         max_zoom=20, subdomains=[]).add_to(m)

    # --- Draw the data ------------------------------------------------------
    if args.mode == "heatmap":
        HeatMap(df[["_lat", "_lon"]].values.tolist(),
                radius=8, blur=6, name="Crash density").add_to(m)
        print(f"heatmap of {len(df):,} points")
    else:
        plot = df
        if len(plot) > args.max_points:
            plot = plot.sample(args.max_points, random_state=0)
            print(f"sampling {args.max_points:,} of {len(df):,} points for markers "
                  f"(use --mode heatmap to show all, or raise --max-points)")

        # Fields to show in each pin's popup (only those present are used)
        popup_fields = {
            "Crossing ID":  find_col(df.columns, "crossing", "id"),
            "State":        find_col(df.columns, "state"),
            "City":         find_col(df.columns, "city"),
            "Warning dev.": find_col(df.columns, "warning"),
            "Trains/day":   find_col(df.columns, "inv_", "train", require_all=True),
            "AADT":         (find_col(df.columns, "aadt")
                             or find_col(df.columns, "inv_", "vehicle", require_all=True)),
            "Date":         find_col(df.columns, "date"),
            "Train speed":  find_col(df.columns, "train", "speed"),
            "Killed":       find_col(df.columns, "killed"),
            "Injured":      find_col(df.columns, "injured"),
        }
        cluster = MarkerCluster(name="Crossings / crashes").add_to(m)
        for _, row in plot.iterrows():
            folium.CircleMarker(
                location=[row["_lat"], row["_lon"]],
                radius=4, weight=1, fill=True, fill_opacity=0.7, color="#c0392b",
                popup=build_popup(row, popup_fields),
            ).add_to(cluster)
        print(f"plotted {len(plot):,} markers")

    folium.LayerControl(collapsed=False).add_to(m)
    m.save(args.out)
    print(f"wrote {args.out}  ->  open it in a browser")


if __name__ == "__main__":
    main()
