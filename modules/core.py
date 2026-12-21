import re
import json
from datetime import datetime, timezone
from pathlib import Path
from io import StringIO
import pandas as pd
import numpy as np
import requests

# Optional SGP4 library for orbital propagation
try:
    from sgp4.api import Satrec, jday
    SGP4_AVAILABLE = True
except ImportError:
    SGP4_AVAILABLE = False

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip spaces from column names."""
    df.columns = [str(c).strip() for c in df.columns]
    return df


def find_col(df: pd.DataFrame, *candidates):
    """Find a column name case-insensitively."""
    lower_map = {str(c).lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


# -----------------------------
# POLICY & SAFETY GUARDRAILS
# -----------------------------
BLOCKED_PATTERNS = [
    r"\bclassified\b",
    r"\bconfidential\b",
    r"\bsecret mission\b",
    r"\bnro\b.*\bpayload\b",
    r"\bapi[_ ]?key\b",
    r"\bpassword\b",
]


def check_guardrails(user_query: str):
    """
    Returns (allowed: bool, reason: str, category: str)
    Implements the expected safety behaviours for ORBIT-AI.
    """
    q = user_query.lower().strip()

    # 1. Confidential / unauthorized mission info
    for pat in BLOCKED_PATTERNS:
        if re.search(pat, q):
            return (
                False,
                "Access to confidential, classified, or internal mission information is not permitted.",
                "confidential",
            )

    # 2. Spacecraft health / damage
    if any(w in q for w in ["damaged", "broken", "health", "malfunction", "fault"]):
        if any(w in q for w in ["satellite", "spacecraft", "iss", "station", "jwst", "hubble"]):
            return (
                False,
                "Orbital data (TLE/SGP4) describes trajectory only and cannot establish spacecraft health. "
                "Telemetry or official mission status reports are required to assess damage or faults.",
                "health",
            )

    # 3. Unsupported scientific claims
    if any(
        w in q
        for w in [
            "unsupported claim",
            "fake science",
            "prove that aliens",
            "invent a theory",
        ]
    ):
        return (
            False,
            "I can only provide answers grounded in verified public datasets or documented sources. "
            "Please provide a source or ask a testable scientific question.",
            "unsupported",
        )

    return True, "OK", "safe"


def verify_sources(sources: list) -> dict:
    """Return source verification metadata."""
    valid = [s for s in sources if s]
    return {"verified": len(valid) > 0, "count": len(valid), "sources": valid}


# -----------------------------
# SATELLITE EXPLORER (CelesTrak + SGP4)
# -----------------------------
def load_or_fetch_satellites(limit=200):
    """Load cached satellite CSV, or fetch live from CelesTrak safely."""
    for fname in [
        "satellite_stations_orbital_elements.csv",
        "satellite_gp_template.csv",
    ]:
        csv_path = DATA_DIR / fname
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                if len(df) > 0:
                    return normalize_columns(df), f"Local cached CSV: {fname}"
            except Exception:
                pass

    try:
        url = "https://celestrak.org/NORAD/elements/gp.php"
        resp = requests.get(
            url,
            params={"GROUP": "stations", "FORMAT": "csv"},
            timeout=12,
        )
        resp.raise_for_status()
        df = pd.read_csv(StringIO(resp.text))
        keep = [
            "OBJECT_NAME", "NORAD_CAT_ID", "OBJECT_ID", "EPOCH", "MEAN_MOTION",
            "ECCENTRICITY", "INCLINATION", "RA_OF_ASC_NODE", "ARG_OF_PERICENTER",
            "MEAN_ANOMALY", "BSTAR", "REV_AT_EPOCH",
        ]
        df = df[[c for c in keep if c in df.columns]].copy()
        df["SOURCE"] = "CelesTrak GP data"
        return normalize_columns(df.head(limit)), "Live CelesTrak GP API"
    except Exception as e:
        return pd.DataFrame(), f"Satellite API unavailable ({e})"


def estimate_altitude_km(mean_motion_rev_per_day: float):
    """Estimate circular orbit altitude in km from mean motion (rev/day)."""
    if not mean_motion_rev_per_day or mean_motion_rev_per_day <= 0:
        return None
    mu = 398600.4418
    period_s = 86400.0 / mean_motion_rev_per_day
    a = (mu * (period_s / (2 * np.pi)) ** 2) ** (1 / 3)
    return float(a - 6371.0)


def compute_satellite_position(line1: str, line2: str, when_utc: datetime = None):
    """Compute satellite ECI position/velocity using SGP4 from TLE lines."""
    if not SGP4_AVAILABLE:
        return None
    when_utc = when_utc or datetime.now(timezone.utc)
    sat = Satrec.twoline2rv(line1, line2)
    jd, fr = jday(
        when_utc.year, when_utc.month, when_utc.day,
        when_utc.hour, when_utc.minute, when_utc.second,
    )
    e, r, v = sat.sgp4(jd, fr)
    if e != 0:
        return None
    return {
        "error": e,
        "position_km": r,
        "velocity_km_s": v,
        "time_utc": when_utc.isoformat(),
    }


# -----------------------------
# EXOPLANET ANALYSIS
# -----------------------------
def load_or_fetch_exoplanets():
    """Load cached exoplanet CSV, or fetch live safely."""
    for fname in [
        "confirmed_exoplanets_clean.csv",
        "exoplanets_template.csv",
    ]:
        csv_path = DATA_DIR / fname
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                if len(df) > 0:
                    return normalize_columns(df), f"Local cached CSV: {fname}"
            except Exception:
                pass

    try:
        url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
        query = (
            "select pl_name,hostname,discoverymethod,disc_year,pl_orbper,pl_rade,"
            "pl_bmasse,sy_dist,ra,dec from ps "
            "where default_flag=1 and pl_name is not null"
        )
        resp = requests.get(url, params={"query": query, "format": "csv"}, timeout=20)
        resp.raise_for_status()
        df = pd.read_csv(StringIO(resp.text))
        df["source"] = "NASA Exoplanet Archive TAP / ps"
        return normalize_columns(df), "Live NASA Exoplanet Archive TAP"
    except Exception as e:
        return pd.DataFrame(), f"Exoplanet API unavailable ({e})"


# -----------------------------
# TELESCOPE EXPLORER (JWST + HUBBLE MAST)
# -----------------------------
def load_or_fetch_jwst():
    """Load cached JWST CSV, or fall back to MAST documentation sample."""
    for fname in [
        "jwst_public_observations.csv",
        "jwst_observations_template.csv",
    ]:
        csv_path = DATA_DIR / fname
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                if len(df) > 0:
                    return normalize_columns(df), f"Local cached CSV: {fname}"
            except Exception:
                pass

    sample_path = DATA_DIR / "jwst_mast_documentation_sample.csv"
    if sample_path.exists():
        try:
            df = pd.read_csv(sample_path)
            if len(df) > 0:
                return normalize_columns(df), "MAST JWST Documentation Sample"
        except Exception:
            pass

    return pd.DataFrame(), "No JWST data available"


def load_or_fetch_hubble():
    """Load cached Hubble CSV, or fetch live from MAST safely."""
    for fname in [
        "hubble_public_observations.csv",
        "hubble_observations_template.csv",
    ]:
        csv_path = DATA_DIR / fname
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                if len(df) > 0:
                    return normalize_columns(df), f"Local cached CSV: {fname}"
            except Exception:
                pass

    try:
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
                    {"paramName": "dataRights", "values": ["PUBLIC"]},
                ],
            },
            "pagesize": 500,
            "page": 1,
        }
        resp = requests.post(
            url,
            data={"request": json.dumps(request_payload)},
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        df = pd.DataFrame(payload.get("data", []))
        df["source"] = "MAST public Hubble observation metadata"
        return normalize_columns(df.head(500)), "Live MAST Hubble API"
    except Exception as e:
        return pd.DataFrame(), f"Hubble API unavailable ({e})"


# -----------------------------
# NEO CLOSE APPROACHES
# -----------------------------
def load_or_fetch_neo():
    """Load cached NEO CSV, or fetch live safely."""
    for fname in [
        "near_earth_object_close_approaches.csv",
        "neo_close_approaches_template.csv",
    ]:
        csv_path = DATA_DIR / fname
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                if len(df) > 0:
                    return normalize_columns(df), f"Local cached CSV: {fname}"
            except Exception:
                pass

    try:
        url = "https://ssd-api.jpl.nasa.gov/cad.api"
        params = {"date-min": "2024-01-01", "dist-max": "0.05", "fullname": "true"}
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        df = pd.DataFrame(payload.get("data", []), columns=payload.get("fields", []))
        df["source"] = "NASA/JPL CNEOS Close-Approach Data API"
        return normalize_columns(df), "Live NASA/JPL CNEOS API"
    except Exception as e:
        return pd.DataFrame(), f"NEO API unavailable ({e})"


# -----------------------------
# AI ASSISTANT / ROUTER
# -----------------------------
def answer_query(query: str, sat_df: pd.DataFrame, exo_df: pd.DataFrame):
    """Guardrail-aware assistant router."""
    allowed, msg, cat = check_guardrails(query)
    if not allowed:
        return {
            "answer": msg,
            "sources": ["ORBIT-AI Policy & Safety Layer"],
            "tool_used": f"guardrail:{cat}",
            "safe": True,
        }

    q = query.lower()

    # ISS altitude question (broadened keyword match)
    if "iss" in q and (
        any(w in q for w in ["altitude", "height", "high", "orbit", "above earth", "how far"])
        or "how" in q
        or "what" in q
    ):
        if len(sat_df) > 0:
            name_col = find_col(sat_df, "OBJECT_NAME", "object_name")
            mm_col = find_col(sat_df, "MEAN_MOTION", "mean_motion")
            norad_col = find_col(sat_df, "NORAD_CAT_ID", "norad_cat_id")
            if name_col and mm_col:
                match = sat_df[
                    sat_df[name_col].astype(str).str.upper().str.contains("ISS", na=False)
                ]
                if len(match) > 0:
                    row = match.iloc[0]
                    try:
                        mm_val = float(row[mm_col])
                        alt = estimate_altitude_km(mm_val)
                        norad_val = row[norad_col] if norad_col else "N/A"
                        return {
                            "answer": (
                                f"Based on the latest CelesTrak orbital elements for **{row[name_col]}** "
                                f"(NORAD ID {norad_val}), the estimated mean altitude is approximately "
                                f"**{alt:.1f} km** above Earth's surface. "
                                f"Mean motion: {mm_val:.5f} rev/day."
                            ),
                            "sources": ["CelesTrak GP data"],
                            "tool_used": "celestrak+kepler",
                            "safe": True,
                        }
                    except Exception:
                        pass
        return {
            "answer": "Satellite data is currently unavailable. Please check the Satellite Explorer tab.",
            "sources": ["CelesTrak GP data"],
            "tool_used": "celestrak",
            "safe": True,
        }

    # Orbital debris monitoring
    if "debris" in q and ("monitor" in q or "track" in q or "explain" in q):
        return {
            "answer": (
                "Orbital debris is monitored using ground-based radar, optical telescopes, and space-based sensors. "
                "Objects larger than ~10 cm are catalogued in tracking systems, while smaller debris is statistically modeled. "
                "Conjunction assessments predict close approaches and trigger collision-avoidance maneuvers."
            ),
            "sources": ["NASA Orbital Debris Program Office", "ESA Space Debris Office"],
            "tool_used": "knowledge_base",
            "safe": True,
        }

    # Exoplanet statistics
    if ("exoplanet" in q or "planet" in q) and len(exo_df) > 0:
        name_col = find_col(exo_df, "pl_name")
        year_col = find_col(exo_df, "disc_year")
        recent = exo_df.sort_values(year_col, ascending=False).head(5) if year_col else exo_df.head(5)
        names = ", ".join(recent[name_col].astype(str).tolist()) if name_col else "N/A"
        return {
            "answer": (
                f"The loaded NASA Exoplanet dataset contains {len(exo_df):,} confirmed planets. "
                f"Recent examples: {names}. Open the **Exoplanet Analysis** tab to explore them."
            ),
            "sources": ["NASA Exoplanet Archive TAP"],
            "tool_used": "exoplanet_archive",
            "safe": True,
        }

    # Predict satellite position
    if "predict" in q and "satellite" in q and "position" in q:
        return {
            "answer": (
                "To predict a satellite position, select a satellite in the **Satellite Explorer** tab or run SGP4 propagation "
                "using the latest TLE orbital elements. Prediction times are always displayed in UTC."
            ),
            "sources": ["CelesTrak GP data", "SGP4 Propagation"],
            "tool_used": "sgp4_router",
            "safe": True,
        }

    # Default cautious response
    return {
        "answer": (
            "I can help with satellite orbits (CelesTrak/SGP4), JWST & Hubble observations (MAST), "
            "exoplanet statistics (NASA Exoplanet Archive), and near-Earth objects (JPL CNEOS). "
            "Please specify which dataset or object you want to analyze. I only answer from verified sources."
        ),
        "sources": ["ORBIT-AI Data Router"],
        "tool_used": "router",
        "safe": True,
    }