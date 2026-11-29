"""Export the Grafana dashboard and each of its panels as PNG images.

Requires the image renderer service defined in docker-compose.yml.

Example:
    python tools/export_panels.py --from now-30d --out figures/grafana
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

DASH_UID = "pdmtwin-line1"


def get(url: str, auth: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"Authorization": f"Basic {auth}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grafana", default="http://localhost:3000")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="pdmtwin-admin")
    ap.add_argument("--from", dest="t_from", default="now-30d")
    ap.add_argument("--to", dest="t_to", default="now")
    ap.add_argument("--width", type=int, default=1600, help="panel width in pixels")
    ap.add_argument("--height", type=int, default=700, help="panel height in pixels")
    ap.add_argument("--scale", type=int, default=2, help="2 = double resolution, sharper in print")
    ap.add_argument("--theme", choices=["light", "dark"], default="light")
    ap.add_argument("--out", default="figures/grafana")
    a = ap.parse_args(argv)

    auth = base64.b64encode(f"{a.user}:{a.password}".encode()).decode()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dash = json.loads(get(f"{a.grafana}/api/dashboards/uid/{DASH_UID}", auth))["dashboard"]
    common = {"from": a.t_from, "to": a.t_to, "theme": a.theme, "scale": a.scale, "tz": "Europe/Rome"}

    # whole dashboard
    rows = max(p["gridPos"]["y"] + p["gridPos"]["h"] for p in dash["panels"])
    height = 40 * rows + 80                    # Grafana grid: about 30 px per row plus margins
    q = urllib.parse.urlencode({**common, "width": a.width, "height": height, "kiosk": "1"})
    (out / "dashboard.png").write_bytes(get(f"{a.grafana}/render/d/{DASH_UID}/x?{q}", auth))
    print("saved", out / "dashboard.png")

    # single panels
    for p in dash["panels"]:
        q = urllib.parse.urlencode({**common, "panelId": p["id"], "width": a.width, "height": a.height})
        f = out / f"{p['id']:02d}_{slug(p['title'])}.png"
        f.write_bytes(get(f"{a.grafana}/render/d-solo/{DASH_UID}/x?{q}", auth))
        print("saved", f)


if __name__ == "__main__":
    main()
