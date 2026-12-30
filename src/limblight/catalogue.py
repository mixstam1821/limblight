"""Bronze layer: the Open Exoplanet Catalogue, flattened to one row per planet.

Nothing is cleaned here. Units and values stay as published, so every later decision
is visible in the dbt models.
"""

from __future__ import annotations

import gzip
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

OEC_URL = "https://raw.githubusercontent.com/OpenExoplanetCatalogue/oec_gzip/master/systems.xml.gz"
EXO_TRANSMIT_URL = "https://github.com/elizakempton/Exo_Transmit"

PLANET_FIELDS = {
    "mass": "mass_mjup", "radius": "radius_rjup", "period": "period_days", "semimajoraxis": "semi_major_axis_au",
    "eccentricity": "eccentricity", "inclination": "inclination_deg", "impactparameter": "impact_parameter",
}
STAR_FIELDS = {
    "mass": "star_mass_msun", "radius": "star_radius_rsun", "temperature": "star_teff_k",
    "metallicity": "star_metallicity", "magV": "mag_v", "magJ": "mag_j", "magK": "mag_k",
}
SCHEMA = pa.schema(
    [("planet_name", pa.string()), ("aliases", pa.list_(pa.string())), ("system_name", pa.string()), ("star_name", pa.string()),
     ("lists", pa.list_(pa.string())), ("is_transiting", pa.bool_()), ("mass_kind", pa.string()),
     ("mass_err_mjup", pa.float64()), ("radius_err_rjup", pa.float64()), ("discovery_method", pa.string()),
     ("discovery_year", pa.int32()), ("distance_pc", pa.float64()), ("ra", pa.string()), ("dec", pa.string()),
     ("ingested_at", pa.timestamp("us", tz="UTC"))]
    + [(c, pa.float64()) for c in (*PLANET_FIELDS.values(), *STAR_FIELDS.values())]
)


def download(url: str, to: Path) -> Path:
    to.parent.mkdir(parents=True, exist_ok=True)
    tmp = to.with_name(to.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    tmp.rename(to)
    return to


def fetch_exo_transmit(to: Path) -> Path:
    if not (to / "Opac").exists():
        to.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", "--depth", "1", EXO_TRANSMIT_URL, str(to)], check=True)
    return to


def number(node, tag: str) -> float | None:
    """A value, or None when it is missing, empty, or only a limit."""
    e = node.find(tag) if node is not None else None
    if e is None or not (e.text or "").strip():
        return None
    try:
        return float(e.text)
    except ValueError:
        return None


def symmetric_error(node, tag: str) -> float | None:
    e = node.find(tag)
    if e is None:
        return None
    sides = [abs(float(e.get(k))) for k in ("errorminus", "errorplus") if e.get(k)]
    return sum(sides) / len(sides) if sides else None


def mass_kind(planet) -> str | None:
    e = planet.find("mass")
    if e is None:
        return None
    if e.get("upperlimit") or e.get("lowerlimit"):
        return "limit"
    if not (e.text or "").strip():
        return None
    return "msini" if e.get("type") == "msini" else "true"


def display_name(names: list[str]) -> str:
    """The name people actually use: K2-18 b rather than EPIC 201912552 b."""
    first = names[0]
    if first.startswith(("EPIC ", "Gliese ", "2MASS ")):
        return next((n for n in names if n.startswith(("K2-", "GJ ", "TRAPPIST-", "TOI-"))), first)
    return first


def rows(root: ET.Element, now: datetime):
    for system in root.iter("system"):
        parents = {child: parent for parent in system.iter() for child in parent}
        for planet in system.iter("planet"):
            host = parents[planet]
            star = host if host.tag == "star" else None  # circumbinary and free-floating planets have none
            year = (planet.findtext("discoveryyear") or "").strip()
            yield {
                "planet_name": display_name(names := [e.text.strip() for e in planet.findall("name") if e.text]),
                "aliases": names,
                "system_name": system.findtext("name"),
                "star_name": star.findtext("name") if star is not None else None,
                "lists": [e.text for e in planet.findall("list") if e.text],
                "is_transiting": (planet.findtext("istransiting") or "").strip() == "1",
                "mass_kind": mass_kind(planet),
                "mass_err_mjup": symmetric_error(planet, "mass"),
                "radius_err_rjup": symmetric_error(planet, "radius"),
                "discovery_method": planet.findtext("discoverymethod"),
                "discovery_year": int(year) if year.isdigit() else None,
                "distance_pc": number(system, "distance"),
                "ra": system.findtext("rightascension"),
                "dec": system.findtext("declination"),
                "ingested_at": now,
                **{c: number(planet, t) for t, c in PLANET_FIELDS.items()},
                **{c: number(star, t) for t, c in STAR_FIELDS.items()},
            }


def ingest(xml_gz: Path, out_dir: Path) -> Path:
    now = datetime.now(UTC)
    with gzip.open(xml_gz) as f:
        root = ET.parse(f).getroot()
    table = pa.Table.from_pylist(list(rows(root, now)), schema=SCHEMA)
    if table.num_rows < 1000:
        raise ValueError(f"only {table.num_rows} planets parsed, refusing to replace the catalogue")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "oec_planets.parquet"
    pq.write_table(table, out)
    return out
