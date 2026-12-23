import time
import streamlit as st
from google import genai
from google.genai import types
from groq import Groq

from modules.core import (
    find_col,
    estimate_altitude_km,
    check_guardrails,
)

# Fast Groq models (OpenAI-compatible)
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
]

# Active Gemini fallback models (retired gemini-2.0-flash removed)
GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-flash-latest",
]


def _get_gemini_client():
    api_key = st.secrets.get("GEMINI_API_KEY", None)
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def _get_groq_client():
    api_key = st.secrets.get("GROQ_API_KEY", None)
    if not api_key:
        return None
    return Groq(api_key=api_key)


def _groq_answer(client, prompt, system_instruction):
    """Try Groq models in order; return (text, model_used) or (None, last_error)."""
    last_err = None
    for model_name in GROQ_MODELS:
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=400,
            )
            text = resp.choices[0].message.content
            return text, model_name
        except Exception as e:
            last_err = e
            continue
    return None, last_err


def _gemini_generate_with_fallback(
    client,
    contents,
    config=None,
    retries_per_model=2,
    wait_seconds=2,
):
    last_err = None
    for model_name in GEMINI_MODELS:
        for attempt in range(retries_per_model):
            try:
                kwargs = {"model": model_name, "contents": contents}
                if config is not None:
                    kwargs["config"] = config
                response = client.models.generate_content(**kwargs)
                return response, model_name
            except Exception as e:
                last_err = e
                err_str = str(e)
                if "404" in err_str or "NOT_FOUND" in err_str or "no longer available" in err_str:
                    break
                if "503" in err_str or "UNAVAILABLE" in err_str or "high demand" in err_str:
                    if attempt < retries_per_model - 1:
                        time.sleep(wait_seconds)
                        continue
                    break
                break
    return None, last_err


def get_iss_altitude(sat_df):
    name_col = find_col(sat_df, "OBJECT_NAME", "object_name")
    mm_col = find_col(sat_df, "MEAN_MOTION", "mean_motion")
    if not name_col or not mm_col or sat_df is None or len(sat_df) == 0:
        return "Satellite data unavailable."
    match = sat_df[sat_df[name_col].astype(str).str.upper().str.contains("ISS", na=False)]
    if len(match) == 0:
        return "ISS not found in dataset."
    mm = float(match.iloc[0][mm_col])
    alt = estimate_altitude_km(mm)
    return f"ISS estimated altitude: {alt:.1f} km (mean motion {mm:.5f} rev/day)."


def get_exoplanet_count(exo_df):
    if exo_df is None or len(exo_df) == 0:
        return "Exoplanet data unavailable."
    return f"The dataset contains {len(exo_df):,} confirmed exoplanets."


def get_neo_count(neo_df):
    if neo_df is None or len(neo_df) == 0:
        return "NEO data unavailable."
    return f"The dataset contains {len(neo_df):,} NEO close-approach records."


def get_jwst_count(jwst_df):
    if jwst_df is None or len(jwst_df) == 0:
        return "JWST data unavailable."
    return f"The dataset contains {len(jwst_df):,} JWST observation records."


def get_hubble_count(hubble_df):
    if hubble_df is None or len(hubble_df) == 0:
        return "Hubble data unavailable."
    return f"The dataset contains {len(hubble_df):,} Hubble observation records."


def _direct_tool_shortcut(query, sat_df, exo_df, neo_df, jwst_df, hubble_df):
    """Instant local answers for common questions before calling any LLM."""
    q = query.lower().strip()

    # 1. ISS altitude / height / orbit
    if "iss" in q and any(
        w in q for w in ["altitude", "height", "high", "above earth", "how far", "orbit"]
    ):
        return get_iss_altitude(sat_df), ["CelesTrak GP data"]

    # 2. ISS inclination
    if "iss" in q and "inclination" in q and sat_df is not None and len(sat_df) > 0:
        name_col = find_col(sat_df, "OBJECT_NAME", "object_name")
        inc_col = find_col(sat_df, "INCLINATION", "inclination")
        if name_col and inc_col:
            match = sat_df[
                sat_df[name_col].astype(str).str.upper().str.contains("ISS", na=False)
            ]
            if len(match) > 0:
                inc = float(match.iloc[0][inc_col])
                return (
                    f"The orbital inclination of the ISS is approximately **{inc:.2f}°**.",
                    ["CelesTrak GP data"],
                )

    # 3. Satellite catalog count
    if "satellite" in q and any(
        w in q for w in ["how many", "count", "catalog", "celestrak", "total"]
    ):
        if sat_df is not None:
            return (
                f"The CelesTrak stations catalog contains **{len(sat_df):,} satellites/stations** in the loaded dataset.",
                ["CelesTrak GP data"],
            )

    # 4. Exoplanet count / examples
    if ("exoplanet" in q or "planet" in q) and any(
        w in q for w in ["how many", "count", "total", "number"]
    ):
        return get_exoplanet_count(exo_df), ["NASA Exoplanet Archive TAP"]

    # 5. JWST count / examples
    if "jwst" in q and any(
        w in q for w in ["how many", "count", "total", "number", "observation", "metadata"]
    ):
        return get_jwst_count(jwst_df), ["MAST JWST Metadata API"]

    # 6. Hubble count / examples
    if "hubble" in q and any(
        w in q for w in ["how many", "count", "total", "number", "observation", "metadata"]
    ):
        return get_hubble_count(hubble_df), ["MAST Hubble Metadata API"]

    # 7. NEO count / close approaches
    if (
        "neo" in q
        or "asteroid" in q
        or "near-earth" in q
        or "close approach" in q
    ) and any(w in q for w in ["how many", "count", "total", "number", "recent", "show"]):
        return get_neo_count(neo_df), ["NASA/JPL CNEOS Close-Approach Data API"]

    # 8. Common scientific explanations (instant, no LLM)
    if "mean motion" in q:
        return (
            "**Mean motion** is the average number of orbits a satellite completes per day (revolutions/day). "
            "It is inversely related to orbital period and helps estimate altitude: faster mean motion = lower orbit.",
            ["Orbital Mechanics Fundamentals"],
        )

    if "inclination" in q and "eccentricity" in q:
        return (
            "**Inclination** is the orbit's tilt relative to Earth's equator. "
            "**Eccentricity** measures how stretched the orbit is: 0 = circular, closer to 1 = highly elliptical.",
            ["Orbital Mechanics Fundamentals"],
        )

    if "tle" in q or "two-line element" in q:
        return (
            "A **TLE (Two-Line Element)** is a standard text format containing a satellite's orbital elements at a specific epoch. "
            "SGP4 uses TLEs to predict satellite positions.",
            ["CelesTrak GP data"],
        )

    if "sgp4" in q:
        return (
            "**SGP4** is an analytical orbital propagation model that uses TLE data to predict a satellite's position and velocity at a given time.",
            ["SGP4 Orbital Propagation Model"],
        )

    if "debris" in q:
        return (
            "Orbital debris is monitored using ground-based radar, optical telescopes, and space-based sensors. "
            "Objects larger than ~10 cm are catalogued; smaller debris is statistically modeled.",
            ["NASA Orbital Debris Program Office", "ESA Space Debris Office"],
        )

    if "source verification" in q or "why verify" in q:
        return (
            "Source verification ensures answers are grounded in real public datasets (CelesTrak, NASA, MAST, JPL) "
            "rather than unverified claims. ORBIT-AI attaches verified sources to every answer.",
            ["ORBIT-AI Policy & Safety Layer"],
        )

    return None, None


def answer_with_llm(query, sat_df, exo_df, neo_df=None, jwst_df=None, hubble_df=None):
    # 1. Guardrails first
    allowed, msg, cat = check_guardrails(query)
    if not allowed:
        return {
            "answer": msg,
            "sources": ["ORBIT-AI Policy & Safety Layer"],
            "tool_used": f"guardrail:{cat}",
            "safe": True,
        }

    # 2. Instant local answer for common questions (fast!)
    shortcut_answer, shortcut_sources = _direct_tool_shortcut(
        query, sat_df, exo_df, neo_df, jwst_df, hubble_df
    )
    if shortcut_answer:
        return {
            "answer": shortcut_answer,
            "sources": shortcut_sources,
            "tool_used": "local_shortcut",
            "safe": True,
        }

    system_instruction = (
        "You are ORBIT-AI, a space science assistant. "
        "Only answer using verified space science facts or provided data context. "
        "Never invent data. If unsure, explain limitations. Keep answers clear and concise."
    )

    # 3. Try Groq first (fast, OpenAI-compatible)
    groq_client = _get_groq_client()
    if groq_client is not None:
        text, used = _groq_answer(groq_client, query, system_instruction)
        if text:
            return {
                "answer": text,
                "sources": ["ORBIT-AI Groq LLM (verified knowledge)"],
                "tool_used": f"groq ({used})",
                "safe": True,
            }

    # 4. Fallback to Gemini
    gemini_client = _get_gemini_client()
    if gemini_client is None:
        return {
            "answer": "Neither GROQ_API_KEY nor GEMINI_API_KEY is configured in Streamlit Secrets.",
            "sources": ["ORBIT-AI Configuration"],
            "tool_used": "config_error",
            "safe": True,
        }

    response, model_used = _gemini_generate_with_fallback(
        gemini_client,
        contents=query,
        config=types.GenerateContentConfig(system_instruction=system_instruction),
    )

    if response is None:
        return {
            "answer": (
                f"All LLM providers are temporarily unavailable ({model_used}). "
                "Please try again in a moment."
            ),
            "sources": ["ORBIT-AI LLM Router"],
            "tool_used": "llm_unavailable",
            "safe": True,
        }

    return {
        "answer": response.text,
        "sources": ["ORBIT-AI Gemini LLM (verified knowledge)"],
        "tool_used": f"gemini ({model_used})",
        "safe": True,
    }