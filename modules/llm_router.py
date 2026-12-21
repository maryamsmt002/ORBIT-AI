import streamlit as st
from google import genai
from google.genai import types

from modules.core import (
    find_col,
    estimate_altitude_km,
    check_guardrails,
)


def _get_client():
    """Initialize Gemini client from Streamlit secrets."""
    api_key = st.secrets.get("GEMINI_API_KEY", None)
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def get_iss_altitude(sat_df):
    name_col = find_col(sat_df, "OBJECT_NAME", "object_name")
    mm_col = find_col(sat_df, "MEAN_MOTION", "mean_motion")
    if not name_col or not mm_col or len(sat_df) == 0:
        return "Satellite data unavailable."
    match = sat_df[sat_df[name_col].astype(str).str.upper().str.contains("ISS", na=False)]
    if len(match) == 0:
        return "ISS not found in dataset."
    mm = float(match.iloc[0][mm_col])
    alt = estimate_altitude_km(mm)
    return f"ISS estimated altitude: {alt:.1f} km (mean motion {mm:.5f} rev/day)."


def get_exoplanet_count(exo_df):
    return f"The dataset contains {len(exo_df):,} confirmed exoplanets."


def get_neo_count(neo_df):
    if neo_df is None:
        return "NEO data unavailable."
    return f"The dataset contains {len(neo_df):,} NEO close-approach records."


def get_jwst_count(jwst_df):
    if jwst_df is None:
        return "JWST data unavailable."
    return f"The dataset contains {len(jwst_df):,} JWST observation records."


def get_hubble_count(hubble_df):
    if hubble_df is None:
        return "Hubble data unavailable."
    return f"The dataset contains {len(hubble_df):,} Hubble observation records."


tools = [
    types.FunctionDeclaration(
        name="get_iss_altitude",
        description="Get the current estimated altitude of the International Space Station from CelesTrak data.",
        parameters={"type": "object", "properties": {}, "required": []},
    ),
    types.FunctionDeclaration(
        name="get_exoplanet_count",
        description="Get the number of confirmed exoplanets in the NASA Exoplanet Archive dataset.",
        parameters={"type": "object", "properties": {}, "required": []},
    ),
    types.FunctionDeclaration(
        name="get_neo_count",
        description="Get the number of near-Earth object close approaches in the JPL CNEOS dataset.",
        parameters={"type": "object", "properties": {}, "required": []},
    ),
    types.FunctionDeclaration(
        name="get_jwst_count",
        description="Get the number of JWST observations in the MAST dataset.",
        parameters={"type": "object", "properties": {}, "required": []},
    ),
    types.FunctionDeclaration(
        name="get_hubble_count",
        description="Get the number of Hubble observations in the MAST dataset.",
        parameters={"type": "object", "properties": {}, "required": []},
    ),
]


def answer_with_llm(query, sat_df, exo_df, neo_df=None, jwst_df=None, hubble_df=None):
    # Guardrails always run first
    allowed, msg, cat = check_guardrails(query)
    if not allowed:
        return {
            "answer": msg,
            "sources": ["ORBIT-AI Policy & Safety Layer"],
            "tool_used": f"guardrail:{cat}",
            "safe": True,
        }

    client = _get_client()
    if client is None:
        return {
            "answer": "GEMINI_API_KEY is not configured in Streamlit Secrets.",
            "sources": ["ORBIT-AI Configuration"],
            "tool_used": "config_error",
            "safe": True,
        }

    try:
        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=query,
            config=types.GenerateContentConfig(
                tools=[types.Tool(function_declarations=tools)],
                system_instruction=(
                    "You are ORBIT-AI, a space science assistant. "
                    "Only answer using provided tool results or verified space science facts. "
                    "Never invent data. If no tool applies, answer cautiously and explain limitations."
                ),
            ),
        )

        if response.function_calls:
            call = response.function_calls[0]
            name = call.name

            if name == "get_iss_altitude":
                tool_result = get_iss_altitude(sat_df)
                sources = ["CelesTrak GP data"]
            elif name == "get_exoplanet_count":
                tool_result = get_exoplanet_count(exo_df)
                sources = ["NASA Exoplanet Archive TAP"]
            elif name == "get_neo_count":
                tool_result = get_neo_count(neo_df)
                sources = ["NASA/JPL CNEOS Close-Approach Data API"]
            elif name == "get_jwst_count":
                tool_result = get_jwst_count(jwst_df)
                sources = ["MAST JWST Metadata API"]
            elif name == "get_hubble_count":
                tool_result = get_hubble_count(hubble_df)
                sources = ["MAST Hubble Metadata API"]
            else:
                tool_result = "Unknown tool."
                sources = ["ORBIT-AI Tool Router"]

            follow_up = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=[
                    types.Content(role="user", parts=[types.Part.from_text(text=query)]),
                    response.candidates[0].content,
                    types.Part.from_function_response(
                        name=name, response={"result": tool_result}
                    ),
                ],
                config=types.GenerateContentConfig(
                    tools=[types.Tool(function_declarations=tools)],
                ),
            )
            final_text = follow_up.text
        else:
            final_text = response.text
            sources = ["ORBIT-AI Gemini LLM (verified knowledge)"]

        return {
            "answer": final_text,
            "sources": sources,
            "tool_used": "gemini_llm",
            "safe": True,
        }

    except Exception as e:
        return {
            "answer": f"Gemini LLM error: {e}",
            "sources": ["ORBIT-AI LLM Router"],
            "tool_used": "llm_error",
            "safe": True,
        }