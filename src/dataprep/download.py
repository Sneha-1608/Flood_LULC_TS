"""
src/dataprep/download.py   (global toolkit)
==========================================
Resumable download of the 6 Sentinel-2 bands per (date, tile) + a scene.json sidecar that records
the processing baseline and the BOA offset (so every later step converts DN -> reflectance correctly,
in any year, for any region).
"""
import json
import os
import time
from pathlib import Path

from src.common.region import offset_dn_for

BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]


def _valid_tif(p):
    try:
        import rasterio
        from rasterio.windows import Window
        with rasterio.open(p) as s:
            s.read(1, window=Window(s.width - 64, s.height - 64, 64, 64))
        return True
    except Exception:
        return False


def fresh_href(href, force_new_token=False):
    """Sign a Planetary Computer asset URL NOW. Strips any old SAS query first: item hrefs signed at search time
    expire (~1 day, or sooner for long runs) and planetary_computer will not re-sign an already-signed URL.
    force_new_token=True also drops the cached SAS token (used after a 403)."""
    import planetary_computer
    base = href.split("?", 1)[0]
    if force_new_token:
        try:
            planetary_computer.sas.TOKEN_CACHE.clear()
        except Exception:
            pass
    return planetary_computer.sign_url(base)


def download_item(item, out_dir, bands=BANDS, retries=4):
    import requests
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for b in bands:
        dst = out_dir / f"{b}.tif"
        if dst.exists() and _valid_tif(dst):
            continue
        force = False
        for attempt in range(retries):
            try:
                tmp = dst.with_suffix(".tif.part")
                with requests.get(fresh_href(item.assets[b].href, force), stream=True, timeout=300) as r:
                    r.raise_for_status()
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 22):
                            f.write(chunk)
                os.replace(tmp, dst)
                if _valid_tif(dst):
                    break
            except Exception as e:
                msg = str(e).split(" for url:")[0]          # never print the long signed URL
                print(f"    {b} attempt {attempt + 1} failed: {msg[:160]}")
                force = "403" in msg or "401" in msg        # expired / invalid token -> fetch a new one
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"Could not download {b} of {item.id}")
    write_scene_json(out_dir, item.id, item.properties.get("s2:processing_baseline"), item.datetime.isoformat(),
                     item.properties.get("eo:cloud_cover"))


def write_scene_json(tile_dir, scene_id, processing_baseline, datetime_iso, cloud=None):
    info = {"id": scene_id, "processing_baseline": processing_baseline, "datetime": datetime_iso, "cloud_cover": cloud,
            "boa_offset_dn": offset_dn_for(processing_baseline, datetime_iso),
            "reflectance_formula": "(DN - boa_offset_dn) / 10000"}
    Path(tile_dir, "scene.json").write_text(json.dumps(info, indent=2))
    return info


def download_selection(sel_df, items_by_id, raw_dir):
    t0 = time.time()
    for i, r in enumerate(sel_df.itertuples(), 1):
        d = Path(raw_dir) / r.date / r.tile
        if (d / "scene.json").exists() and all((d / f"{b}.tif").exists() for b in BANDS):
            continue
        print(f"[{i}/{len(sel_df)}] {r.date} {r.tile} ({r.id})", flush=True)
        download_item(items_by_id[r.id], d)
        print(f"    done, {(time.time() - t0) / 60:.1f} min total", flush=True)


def register_existing(raw_dir, scenes_csv=None):
    """Write scene.json for folders downloaded earlier (e.g. Pune v1) using the scene table or the date rule."""
    import pandas as pd
    tab = pd.read_csv(scenes_csv) if scenes_csv and Path(scenes_csv).exists() else None
    n = 0
    for d in sorted(Path(raw_dir).glob("*/*")):
        if not (d / "B02.tif").exists() or (d / "scene.json").exists():
            continue
        date, tile = d.parent.name, d.name
        pb, sid = None, None
        if tab is not None and {"date", "tile"} <= set(tab.columns):
            m = tab[(tab["date"].astype(str) == date) & (tab["tile"].astype(str) == tile)]
            if len(m):
                sid = str(m.iloc[0].get("id"))
                pb = m.iloc[0].get("processing_baseline") if "processing_baseline" in m.columns else None
        write_scene_json(d, sid, pb, date)
        n += 1
    return n
