# app.py
# --- Uber Ride Analytics: Interactive Streamlit Dashboard ---
# Author: Your Name
# How to run:
#   1) pip install -U streamlit pandas numpy plotly duckdb python-dateutil
#   2) streamlit run app.py
#
# Notes:
# - Works with the Kaggle dataset "Uber Ride Analytics Dashboard" (CSV), but is schema-flexible.
# - Includes a column-mapping UI so you can point the app at *any* similar schema.
# - Optional geo views appear if you map latitude/longitude.

from __future__ import annotations
import io
import os
import re
import json
import time
from dataclasses import dataclass
from typing import Optional, Dict, List

import numpy as np
import pandas as pd
import duckdb
from dateutil.relativedelta import relativedelta

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------
# Page config & theming
# ------------------------------
st.set_page_config(
    page_title="Uber Ride Analytics",
    page_icon="🚕",
    layout="wide",
)

CUSTOM_CSS = """
<style>
/***** Soft cards *****/
.kpi-card {
  padding: 18px 20px; border-radius: 16px; background: rgba(0,0,0,0.03);
  border: 1px solid rgba(0,0,0,0.06);
}
.kpi-label { font-size: 0.85rem; color: rgba(0,0,0,0.6); margin-bottom: 6px; }
.kpi-value { font-size: 1.6rem; font-weight: 700; }

/***** Sidebar tweaks *****/
section[data-testid="stSidebar"] { min-width: 320px; }

/***** Subtle section headers *****/
.h-subtle { font-size: 0.95rem; letter-spacing: .02em; color: rgba(0,0,0,0.55); text-transform: uppercase; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ------------------------------
# Utilities
# ------------------------------
@dataclass
class Schema:
    dt: Optional[str] = None
    revenue: Optional[str] = None
    bookings: Optional[str] = None
    rating: Optional[str] = None
    vehicle: Optional[str] = None
    distance: Optional[str] = None
    duration: Optional[str] = None
    pickup_lat: Optional[str] = None
    pickup_lng: Optional[str] = None
    drop_lat: Optional[str] = None
    drop_lng: Optional[str] = None
    pickup_area: Optional[str] = None
    drop_area: Optional[str] = None


def _guess(df: pd.DataFrame, patterns: List[str]) -> Optional[str]:
    cols = list(df.columns)
    low = [c.lower() for c in cols]
    for p in patterns:
        for i, c in enumerate(low):
            if re.search(p, c):
                return cols[i]
    return None


def _coerce_datetime(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", infer_datetime_format=True)


@st.cache_data(show_spinner=False)
def load_csv(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def derive_calendar(df: pd.DataFrame, dt_col: str) -> pd.DataFrame:
    df = df.copy()
    df[dt_col] = _coerce_datetime(df[dt_col])
    df = df.loc[df[dt_col].notna()].reset_index(drop=True)
    df["date"] = df[dt_col].dt.date
    df["year"] = df[dt_col].dt.year
    df["month"] = df[dt_col].dt.to_period("M").astype(str)
    df["week"] = df[dt_col].dt.to_period("W").apply(lambda p: p.start_time.date())
    df["dow"] = df[dt_col].dt.day_name()
    df["hour"] = df[dt_col].dt.hour
    return df


def kpi_card(label: str, value: str):
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------
# Sidebar: Data loader and schema mapping
# ------------------------------
with st.sidebar:
    st.title("🚕 Uber Ride Analytics")
    st.caption("Interactive dashboard with schema mapping and optional geo views.")

    choice = st.radio("Load data from", ["Upload CSV", "Sample (empty scaffold)"])
    df: Optional[pd.DataFrame] = None
    if choice == "Upload CSV":
        file = st.file_uploader("Upload the Kaggle CSV", type=["csv"]) 
        if file is not None:
            df = load_csv(file.read())
    else:
        st.info("Upload your CSV on the left to begin. The UI will adapt to your schema.")

    if df is not None:
        st.divider()
        st.subheader("Map your columns")
        # Guesses
        g_dt = _guess(df, [r"date|time|timestamp|datetime|trip_time|ride_time|booking_time"]) 
        g_rev = _guess(df, [r"revenue|fare|amount|price|total|earning"]) 
        g_bk = _guess(df, [r"count|bookings|rides|trips|num_ride|num_trip"]) 
        g_rt = _guess(df, [r"rating|stars"]) 
        g_v = _guess(df, [r"vehicle|car|cab|service|product|type"]) 
        g_dist = _guess(df, [r"distance|km|miles"]) 
        g_dur = _guess(df, [r"duration|mins|minutes|seconds|time_taken"]) 
        g_plat = _guess(df, [r"pickup.*lat|pick.*lat"]) 
        g_plng = _guess(df, [r"pickup.*lon|pickup.*lng|pick.*lon|pick.*lng"]) 
        g_dlat = _guess(df, [r"drop.*lat|dest.*lat"]) 
        g_dlng = _guess(df, [r"drop.*lon|drop.*lng|dest.*lon|dest.*lng"]) 
        g_parea = _guess(df, [r"pickup.*area|pickup.*zone|pickup.*city|pickup.*loc|source"]) 
        g_darea = _guess(df, [r"drop.*area|drop.*zone|drop.*city|drop.*loc|destination"]) 

        cols = [None] + list(df.columns)
        schema = Schema(
            dt=st.selectbox("Datetime column *", options=cols, index=(cols.index(g_dt) if g_dt in cols else 0)),
            revenue=st.selectbox("Revenue/Fare", options=cols, index=(cols.index(g_rev) if g_rev in cols else 0)),
            bookings=st.selectbox("Bookings (count per row)", options=cols, index=(cols.index(g_bk) if g_bk in cols else 0)),
            rating=st.selectbox("Rating", options=cols, index=(cols.index(g_rt) if g_rt in cols else 0)),
            vehicle=st.selectbox("Vehicle type / product", options=cols, index=(cols.index(g_v) if g_v in cols else 0)),
            distance=st.selectbox("Distance (km/mi)", options=cols, index=(cols.index(g_dist) if g_dist in cols else 0)),
            duration=st.selectbox("Duration (min)", options=cols, index=(cols.index(g_dur) if g_dur in cols else 0)),
            pickup_lat=st.selectbox("Pickup latitude", options=cols, index=(cols.index(g_plat) if g_plat in cols else 0)),
            pickup_lng=st.selectbox("Pickup longitude", options=cols, index=(cols.index(g_plng) if g_plng in cols else 0)),
            drop_lat=st.selectbox("Drop latitude", options=cols, index=(cols.index(g_dlat) if g_dlat in cols else 0)),
            drop_lng=st.selectbox("Drop longitude", options=cols, index=(cols.index(g_dlng) if g_dlng in cols else 0)),
            pickup_area=st.selectbox("Pickup area/city", options=cols, index=(cols.index(g_parea) if g_parea in cols else 0)),
            drop_area=st.selectbox("Drop area/city", options=cols, index=(cols.index(g_darea) if g_darea in cols else 0)),
        )

        if not schema.dt:
            st.error("Please map at least a datetime column to proceed.")
        else:
            df = derive_calendar(df, schema.dt)

            # Sidebar filters
            st.subheader("Filters")
            dmin, dmax = df["date"].min(), df["date"].max()
            dr = st.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)

            mask = (df["date"] >= pd.to_datetime(dr[0]).date()) & (df["date"] <= pd.to_datetime(dr[1]).date())

            if schema.vehicle:
                vehicles = sorted([v for v in df[schema.vehicle].dropna().unique().tolist()][:100])
                vsel = st.multiselect("Vehicle types", vehicles, default=vehicles[: min(5, len(vehicles))])
                if vsel:
                    mask &= df[schema.vehicle].isin(vsel)

            if schema.pickup_area:
                areas = sorted([v for v in df[schema.pickup_area].dropna().unique().tolist()][:200])
                asel = st.multiselect("Pickup areas", areas)
                if asel:
                    mask &= df[schema.pickup_area].isin(asel)

            df_f = df.loc[mask].copy()
    else:
        df_f = None

# ------------------------------
# Main body: KPIs & Visuals
# ------------------------------
st.title("Uber Ride Analytics Dashboard")
st.caption("Schema-flexible dashboard. Map your columns in the sidebar, then explore.")

if df_f is None:
    st.info("Upload a CSV and map your columns to see the dashboard.")
    st.stop()

# Numeric columns
revenue_col = schema.revenue
bookings_col = schema.bookings
rating_col = schema.rating

# Compute KPIs robustly
def _safe_sum(series: Optional[pd.Series]) -> float:
    if series is None:
        return 0.0
    return pd.to_numeric(series, errors="coerce").fillna(0).sum()


def _safe_mean(series: Optional[pd.Series]) -> float:
    if series is None:
        return float("nan")
    return pd.to_numeric(series, errors="coerce").mean()


c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Total rides", f"{len(df_f):,}")
with c2:
    total_rev = _safe_sum(df_f[revenue_col]) if revenue_col else 0
    kpi_card("Total revenue", f"{total_rev:,.2f}")
with c3:
    avg_rating = _safe_mean(df_f[rating_col]) if rating_col else float("nan")
    kpi_card("Avg rating", f"{avg_rating:0.2f}" if not np.isnan(avg_rating) else "—")
with c4:
    if schema.distance:
        avg_dist = _safe_mean(df_f[schema.distance])
        kpi_card("Avg distance", f"{avg_dist:0.2f}")
    else:
        kpi_card("Avg distance", "—")

st.divider()

# ------------------------------
# Time Series: Bookings & Revenue
# ------------------------------
left, right = st.columns([2, 1])

with left:
    st.subheader("Bookings over time")
    # If there's a bookings/count column, sum it; otherwise count rows
    if bookings_col:
        ts = (
            df_f.groupby("date")[bookings_col]
            .apply(lambda s: pd.to_numeric(s, errors="coerce").fillna(0).sum())
            .reset_index(name="bookings")
        )
    else:
        ts = df_f.groupby("date").size().reset_index(name="bookings")

    fig_b = px.line(ts, x="date", y="bookings")
    fig_b.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=380)
    st.plotly_chart(fig_b, use_container_width=True)

with right:
    st.subheader("Revenue by vehicle (top 8)")
    if revenue_col and schema.vehicle and schema.vehicle in df_f.columns:
        tb = (
            df_f.assign(_rev=pd.to_numeric(df_f[revenue_col], errors="coerce").fillna(0))
            .groupby(schema.vehicle)["_rev"].sum()
            .nlargest(8)
            .reset_index()
        )
        fig_r = px.bar(tb, x="_rev", y=schema.vehicle, orientation="h")
        fig_r.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=380)
        st.plotly_chart(fig_r, use_container_width=True)
    else:
        st.info("Map revenue and vehicle columns to see this view.")

st.divider()

# ------------------------------
# Ratings & Heatmap
# ------------------------------
c1, c2 = st.columns(2)
with c1:
    st.subheader("Rating distribution")
    if rating_col and rating_col in df_f.columns:
        rd = pd.to_numeric(df_f[rating_col], errors="coerce").dropna()
        fig_rd = px.histogram(rd, nbins=30)
        fig_rd.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=360)
        st.plotly_chart(fig_rd, use_container_width=True)
    else:
        st.info("Map a rating column to view distribution.")

with c2:
    st.subheader("Activity heatmap (Day of week × Hour)")
    heat = (
        df_f.groupby(["dow", "hour"]).size().reset_index(name="rides")
    )
    # Order DOW
    cats = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    heat["dow"] = pd.Categorical(heat["dow"], categories=cats, ordered=True)
    heat = heat.sort_values(["dow","hour"]) 
    fig_h = px.density_heatmap(heat, x="hour", y="dow", z="rides", nbinsx=24, histfunc="avg")
    fig_h.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=360)
    st.plotly_chart(fig_h, use_container_width=True)

st.divider()

# ------------------------------
# Top routes and optional map
# ------------------------------
st.subheader("Top routes / corridors")
if schema.pickup_area and schema.drop_area and schema.pickup_area in df_f.columns and schema.drop_area in df_f.columns:
    routes = (
        df_f.groupby([schema.pickup_area, schema.drop_area]).size().reset_index(name="rides")
        .sort_values("rides", ascending=False).head(15)
    )
    st.dataframe(routes, use_container_width=True)
else:
    st.info("Map pickup/drop area columns to see top corridors.")

st.subheader("Map of pickups (sampled)")
if schema.pickup_lat and schema.pickup_lng and schema.pickup_lat in df_f.columns and schema.pickup_lng in df_f.columns:
    # show a sample to keep the app snappy
    df_map = df_f[[schema.pickup_lat, schema.pickup_lng]].dropna().head(5000)
    df_map.columns = ["lat","lon"]
    st.map(df_map, latitude="lat", longitude="lon", size=1, zoom=10)
else:
    st.info("Map pickup latitude/longitude to enable the map.")

st.divider()

# ------------------------------
# Download: filtered slice
# ------------------------------
st.subheader("Export filtered data")
@st.cache_data
def _to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")

btn = st.download_button(
    "Download current filtered slice (CSV)", data=_to_csv_bytes(df_f), file_name="uber_filtered.csv", mime="text/csv"
)

# ------------------------------
# (Optional) DuckDB SQL scratchpad (power users)
# ------------------------------
with st.expander("SQL scratchpad (DuckDB) — optional"):
    st.caption("Run ad‑hoc SQL on the filtered DataFrame using DuckDB. Table name: df.")
    q = st.text_area("SQL", value="SELECT date, COUNT(*) AS rides FROM df GROUP BY 1 ORDER BY 1 LIMIT 200")
    if st.button("Run SQL"):
        try:
            con = duckdb.connect(database=":memory:")
            con.register("df", df_f)
            out = con.execute(q).df()
            st.dataframe(out, use_container_width=True)
        except Exception as e:
            st.error(f"SQL error: {e}")


# pip install langchain langchain-openai langchain-community sqlalchemy
import duckdb
from sqlalchemy import create_engine
from langchain_community.utilities import SQLDatabase
from langchain_openai import ChatOpenAI
from langchain.chains import create_sql_query_chain

tab_main, tab_nl = st.tabs(["Dashboard", "Ask (NL→SQL)"])

with tab_nl:
    st.caption("Ask questions in natural language. We’ll compile to SQL over the filtered data.")
    q = st.text_input("Question", placeholder="weekly bookings by vehicle in July")
    if q:
        # Register filtered frame as table
        con = duckdb.connect(":memory:")
        con.register("uber", df_f)  # table name: uber

        engine = create_engine("duckdb:///:memory:")
        # Expose the same table to SQLAlchemy
        with engine.connect() as _:
            pass
        db = SQLDatabase(engine)
        # Minimal model (swap with your provider)
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

        # Create query chain
        chain = create_sql_query_chain(llm, db, dialect="duckdb")
        prompt = (
            "Table name is uber. Use valid DuckDB SQL. Prefer GROUP BY/aggregates.\n"
            "Columns include: " + ", ".join(df_f.columns[:50])
        )
        sql = chain.invoke({"question": q, "table_info": prompt})

        st.code(sql, language="sql")
        try:
            out = con.execute(sql).df()
            st.dataframe(out, use_container_width=True)
            # naive auto-plot
            if set(["date","bookings"]).issubset(out.columns):
                st.plotly_chart(px.line(out, x="date", y="bookings"), use_container_width=True)
        except Exception as e:
            st.error(f"SQL failed: {e}")
