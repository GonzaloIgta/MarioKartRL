"""
Download Luigi Circuit 150cc (.rkg) ghosts from ChadSoft's public Time Trials JSON API.

Usage:
    python download_ghosts.py --count 15 --out_dir ghosts
"""
import argparse
import os
import time
from urllib.parse import urljoin

import requests

from rkg_decoder import parse_rkg, rkg_to_step_actions

BASE_URL = "https://tt.chadsoft.co.uk"
HEADERS = {"User-Agent": "MarioKartRL-Research/1.0 (polite rate-limited downloader)"}


def fetch_json(url: str):
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    return resp.json()


def find_luigi_circuit_150cc_url() -> str:
    """Locate the standard 150cc Luigi Circuit (trackId 0x08) leaderboard JSON URL."""
    index_urls = [
        f"{BASE_URL}/original-track-leaderboards.json",
        f"{BASE_URL}/index.json",
    ]
    for idx_url in index_urls:
        try:
            data = fetch_json(idx_url)
        except Exception:
            continue

        # Direct leaderboards list
        lbs = data.get("leaderboards", [])
        if not lbs and "_links" in data:
            for k, v in data["_links"].items():
                if "original" in k.lower() and isinstance(v, dict) and "href" in v:
                    sub = fetch_json(urljoin(BASE_URL, v["href"]))
                    lbs = sub.get("leaderboards", [])
                    break

        candidates = []
        for lb in lbs:
            name = str(lb.get("name", "")).lower()
            tid = str(lb.get("trackId", "")).lower()
            is_200 = bool(lb.get("200cc", False)) or ("200cc" in name)
            is_glitch = ("glitch" in name) or ("shortcut" in name) or (lb.get("categoryId") not in (None, 0, 2))
            if ("luigi circuit" in name or tid in ("08", "8")) and not is_200:
                href = (lb.get("_links", {}).get("item", {}) or {}).get("href") or lb.get("href")
                if href:
                    candidates.append((is_glitch, name, urljoin(BASE_URL, href)))

        if candidates:
            # Prefer non-glitch standard 150cc
            candidates.sort(key=lambda x: x[0])
            print(f"Found leaderboard: {candidates[0][1]} -> {candidates[0][2]}")
            return candidates[0][2]

    raise RuntimeError("Could not locate Luigi Circuit 150cc leaderboard on tt.chadsoft.co.uk")


def extract_rkg_href(ghost: dict):
    """Extract .rkg URL from a ChadSoft ghost entry."""
    if "href" in ghost and str(ghost["href"]).endswith(".rkg"):
        return urljoin(BASE_URL, ghost["href"])
    links = ghost.get("_links", {})
    for key in ("rkg", "item", "self"):
        entry = links.get(key)
        if isinstance(entry, dict) and "href" in entry:
            h = str(entry["href"])
            if h.endswith(".rkg"):
                return urljoin(BASE_URL, h)
            # ChadSoft ghost JSON URL `/rkgd/...json` -> `/rkgd/...rkg`
            if h.endswith(".json") and "/rkgd/" in h:
                return urljoin(BASE_URL, h[:-5] + ".rkg")
    return None


def main():
    parser = argparse.ArgumentParser(description="Download Luigi Circuit 150cc .rkg ghosts from ChadSoft.")
    parser.add_argument("--count", type=int, default=15, help="Number of .rkg ghosts to download")
    parser.add_argument("--out_dir", type=str, default="ghosts", help="Output directory")
    parser.add_argument("--delay", type=float, default=1.0, help="Polite delay (seconds) between requests")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    lb_url = find_luigi_circuit_150cc_url()
    sep = "&" if "?" in lb_url else "?"
    lb_data = fetch_json(f"{lb_url}{sep}limit={max(60, args.count * 4)}")
    ghosts = lb_data.get("ghosts", [])
    print(f"Fetched {len(ghosts)} leaderboard entries.")

    # Prefer Funky Kong (driverId=16) + Flame Runner (vehicleId=22) when fields are present
    preferred = [g for g in ghosts if g.get("vehicleId") == 22 and g.get("driverId") in (16, None)]
    selected = preferred if len(preferred) >= args.count else ghosts

    downloaded = 0
    for idx, g in enumerate(selected):
        if downloaded >= args.count:
            break
        rkg_url = extract_rkg_href(g)
        if not rkg_url:
            continue

        player = str(g.get("player", f"p{idx}")).strip()
        safe_player = "".join(c for c in player if c.isalnum() or c in ("-", "_"))[:20] or f"g{idx}"
        out_name = f"lc_{downloaded+1:02d}_{safe_player}.rkg"
        out_path = os.path.join(args.out_dir, out_name)

        try:
            time.sleep(args.delay)
            resp = requests.get(rkg_url, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            if not resp.content.startswith(b"RKGD"):
                print(f"[SKIP] {rkg_url} did not return RKGD data")
                continue
            with open(out_path, "wb") as f:
                f.write(resp.content)

            # Immediately verify with rkg_decoder
            parsed = parse_rkg(out_path)
            acts = rkg_to_step_actions(parsed, frameskip=4)
            r_pct = 100.0 * sum(1 for fr in parsed["frames"] if fr["drift_r"]) / max(1, parsed["n_frames"])
            up_pct = 100.0 * sum(1 for fr in parsed["frames"] if fr["trick_up"]) / max(1, parsed["n_frames"])
            print(f"[{downloaded+1:2d}/{args.count}] {out_name:30s} | time={parsed['time_str']} | "
                  f"steps={len(acts):4d} | R={r_pct:4.1f}% | Up={up_pct:4.1f}%")
            downloaded += 1
        except Exception as e:
            print(f"[WARN] Failed {rkg_url}: {e}")

    print(f"\nDone! Downloaded and verified {downloaded} .rkg ghosts in '{args.out_dir}'.")


if __name__ == "__main__":
    main()
