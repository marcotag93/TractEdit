"""Read atlas label IDs, names and optional RGB triples."""

import csv
from pathlib import Path


def read_atlas_lut(path):
    path = Path(path)
    names, colors = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        lines = (line for line in stream if line.strip() and not line.lstrip().startswith("#"))
        if path.suffix.lower() in (".csv", ".tsv"):
            rows = csv.DictReader(lines, delimiter="," if path.suffix.lower() == ".csv" else "\t")
            headers = {key.lower().strip(): key for key in rows.fieldnames or ()}
            idx = next((headers[k] for k in ("index", "id", "label_id") if k in headers), None)
            name = next((headers[k] for k in ("name", "label", "region") if k in headers), None)
            if not idx or not name:
                raise ValueError("Atlas table requires index/id and name/label columns.")
            rgb = [headers[k] for k in ("r", "g", "b") if k in headers]
            records = ([row[idx], row[name], *(row[k] for k in rgb)] for row in rows)
        else:
            records = (line.split()[:5] for line in lines)
        for row in records:
            if len(row) not in (2, 5) or any(value is None for value in row):
                raise ValueError("Invalid atlas lookup row.")
            key = int(row[0])
            name = row[1].strip()
            if key in names or not name or not -(2**31) <= key < 2**31:
                raise ValueError("Invalid or duplicate atlas label.")
            names[key] = name
            if len(row) == 5:
                rgb = tuple(int(value) for value in row[2:])
                if min(rgb) < 0 or max(rgb) > 255:
                    raise ValueError("Atlas RGB values must be in [0, 255].")
                colors[key] = rgb + (200,)
    if not names:
        raise ValueError("Empty atlas lookup table.")
    return names, colors
