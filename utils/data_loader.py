import json
from pathlib import Path

import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier

# Project root = the folder that contains app.py (one level above utils/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Only the columns the dashboard actually uses (keeps memory low)
USE_COLS = [
    "Year", "Month", "Day_of_Week", "Hour", "Accident_Severity",
    "Urban_or_Rural_Area", "Junction_Control", "Junction_Detail",
    "Light_Conditions", "Road_Surface_Conditions", "Road_Type",
    "Speed_limit", "Weather_Conditions",
]


# cache_resource returns the same object (no copy on every rerun).
# app.py never modifies df in place; it always works on filtered copies.
@st.cache_resource
def load_data():
    df = pd.read_csv(
        BASE_DIR / "road_safety_data.csv",
        usecols=USE_COLS,
        dtype={"Year": "int16", "Speed_limit": "int16", "Hour": "float32"},
    )
    return df


@st.cache_resource
def load_model():
    model = CatBoostClassifier()
    model.load_model(str(BASE_DIR / "catboost_model.cbm"))
    return model


@st.cache_data
def load_config():
    with open(BASE_DIR / "config.json", "r") as file:
        config = json.load(file)
    return config
