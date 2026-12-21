"""
ORBIT-AI live data extractor
Downloads and cleans public orbital, exoplanet, near-Earth-object, JWST, and Hubble metadata.

Run:
    pip install -r requirements.txt
    python scripts/download_clean_data.py

Outputs are written to data/.
Network access is required when this script is run.
"""

from pathlib import Path
from datetime import date
from io import StringIO
import json
import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
OUT.mkdir(exist_ok=True)
TIMEOUT = 45


def save_csv(df, filename):
    df.columns = [str(c).strip() for c in df.columns]
    df = df.drop_duplicates()
    df.to_csv(OUT / filename, index=False)
    print(f"Saved {len(df):,} rows -> data/{filename}")


def download_celestrak_stations():
    """CelesTrak is a public orbital-element provider."""
    url = "https://celestrak.org/NORAD/elements/gp.php"
    response = requests.get(
        url, params={"GROUP": "stations", "FORMAT": "JSON"}, timeout=TIMEOUT
    )
    response.raise_for_status()
    rows = response.json()
    df = pd.DataFrame(rows)
    keep = [
        "OBJECT_NAME", "NORAD_CAT_ID", "OBJECT_ID", "EPOCH", "MEAN_MOTION",
        "ECCENTRICITY", "INCLINATION", "RA_OF_ASC_NODE", "ARG_OF_PERICENTER",
        "MEAN_ANOMALY", "BSTAR", "REV_AT_EPOCH"
    ]
    df = df[[c for c in keep if c in df.columns]].copy()
    numeric = [
        "NORAD_CAT_ID", "MEAN_MOTION", "ECCENTRICITY", "INCLINATION",
        "RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY", "BSTAR", "REV_AT_EPOCH"
    ]
    for col in numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["SOURCE"] = "CelesTrak GP data"
    save_csv(df, "satellite_stations_orbital_elements.csv")


def download_exoplanets():
    """NASA Exoplanet Archive TAP service; returns one default solution per planet."""
    url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    query = (
        "select pl_name,hostname,discoverymethod,disc_year,pl_orbper,pl_rade,"
        "pl_bmasse,sy_dist,ra,dec from ps "
        "where default_flag=1 and pl_name is not null"
    )
    response = requests.get(
        url, params={"query": query, "format": "csv"}, timeout=TIMEOUT
    )
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text))
    numeric = [
        "disc_year", "pl_orbper", "pl_rade", "pl_bmasse", "sy_dist", "ra", "dec"
    ]
    for col in numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["source"] = "NASA Exoplanet Archive TAP / ps"
    save_csv(df, "confirmed_exoplanets_clean.csv")


def download_cneos_close_approaches():
    """JPL CNEOS close-approach data, from 2024-01-01 through today's date."""
    url = "https://ssd-api.jpl.nasa.gov/cad.api"
    params = {
        "date-min": "2024-01-01",
        "date-max": date.today().isoformat(),
        "dist-max": "0.05",
        "fullname": "true"
    }
    response = requests.get(url, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    fields = payload.get("fields", [])
    rows = payload.get("data", [])
    df = pd.DataFrame(rows, columns=fields)
    for col in ["jd", "dist", "dist_min", "v_rel", "v_inf", "t_sigma_f", "h"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["source"] = "NASA/JPL CNEOS Close-Approach Data API"
    save_csv(df, "near_earth_object_close_approaches.csv")
    with open(OUT / "cneos_query_metadata.json", "w", encoding="utf-8") as f:
        json.dump(payload.get("signature", {}), f, indent=2)


def download_jwst_observations():
    """Query public JWST observation metadata using MAST API directly."""
    url = "https://mast.stsci.edu/api/v0/invoke"
    request_payload = {
        "service": "Mast.Caom.Filtered",
        "format": "json",
        "params": {
            "columns": (
                "obs_collection,obs_id,target_name,instrument_name,"
                "dataproduct_type,calib_level,t_min,t_max,t_exptime,"
                "proposal_id,dataRights,s_ra,s_dec,obsid"
            ),
            "filters": [
                {"paramName": "obs_collection", "values": ["JWST"]},
                {"paramName": "dataRights", "values": ["PUBLIC"]}
            ]
        },
        "pagesize": 500,
        "page": 1
    }
    response = requests.post(
        url,
        data={"request": json.dumps(request_payload)},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()
    df = pd.DataFrame(payload.get("data", []))
    df["source"] = "MAST public JWST observation metadata"
    save_csv(df.head(500), "jwst_public_observations.csv")


def download_hubble_observations():
    """Query public Hubble (HST) observation metadata using MAST API directly."""
    url = "https://mast.stsci.edu/api/v0/invoke"
    request_payload = {
        "service": "Mast.Caom.Filtered",
        "format": "json",
        "params": {
            "columns": (
                "obs_collection,obs_id,target_name,instrument_name,"
                "dataproduct_type,calib_level,t_min,t_max,t_exptime,"
                "proposal_id,dataRights,s_ra,s_dec,obsid"
            ),
            "filters": [
                {"paramName": "obs_collection", "values": ["HST"]},
                {"paramName": "dataRights", "values": ["PUBLIC"]}
            ]
        },
        "pagesize": 500,
        "page": 1
    }
    response = requests.post(
        url,
        data={"request": json.dumps(request_payload)},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()
    df = pd.DataFrame(payload.get("data", []))
    df["source"] = "MAST public Hubble observation metadata"
    save_csv(df.head(500), "hubble_public_observations.csv")


if __name__ == "__main__":
    jobs = [
        ("CelesTrak satellite orbital elements", download_celestrak_stations),
        ("NASA Exoplanet Archive", download_exoplanets),
        ("NASA/JPL CNEOS close approaches", download_cneos_close_approaches),
        ("MAST JWST public observations", download_jwst_observations),
        ("MAST Hubble public observations", download_hubble_observations),
    ]
    failures = []
    for label, job in jobs:
        print(f"\n--- {label} ---")
        try:
            job()
        except Exception as exc:
            failures.append((label, str(exc)))
            print(f"FAILED: {exc}")
    if failures:
        print("\nSome downloads failed; other datasets may still have succeeded:")
        for label, message in failures:
            print(f"- {label}: {message}")
        print("Check internet access, service status, and the README troubleshooting notes.")