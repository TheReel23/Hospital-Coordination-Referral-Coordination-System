"""Streamlit dashboard: live facility state from the API, a recommendation widget, and thesis results."""
import os, glob
import pandas as pd, requests, streamlit as st
import plotly.express as px

API = os.environ.get("API_URL", "http://localhost:8000")
RES = os.path.join(os.path.dirname(__file__), "..", "results")
st.set_page_config(page_title="Gandaki referral prototype", layout="wide")
st.title("Gandaki referral coordination (synthetic data)")
tab1, tab2, tab3 = st.tabs(["Capacity map", "Recommend", "Experiment results"])

with tab1:
    try:
        fac = pd.DataFrame(requests.get(f"{API}/facilities", timeout=5).json())
        st.map(fac[["lat", "lon"]])
        fac["staffed beds (G/ICU/O)"] = fac.beds.apply(lambda b: f"{b['general']}/{b['icu']}/{b['obstetric']}")
        st.dataframe(fac[["id", "name", "staffed beds (G/ICU/O)", "source"]], hide_index=True)
    except Exception as e:
        st.error(f"API not reachable at {API}: {e}")

with tab2:
    origins = ["Jomsom (Mustang)", "Chame (Manang)", "Beni (Myagdi)", "Kusma (Parbat)", "Gorkha", "Besisahar (Lamjung)", "Burtibang (Baglung)"]
    need = st.selectbox("Bed type needed", ["general", "icu", "obstetric"])
    origin = st.selectbox("Referring facility", origins)
    if st.button("Rank hospitals"):
        r = requests.post(f"{API}/recommend", json=dict(need=need, origin=origin), timeout=5)
        st.dataframe(pd.DataFrame(r.json()), hide_index=True) if r.ok else st.error(r.text)

with tab3:
    f = os.path.join(RES, "E3_summary.csv")
    if os.path.exists(f):
        d = pd.read_csv(f); d = d[d.p == 0]
        st.plotly_chart(px.line(d, x="N", y="V", color="S", log_x=True, markers=True,
                                title="Value over nearest (drop in re-referral rate) vs reporting interval N (h)"))
    for name in ("herding_test.csv", "E3b_report_attribution.csv", "E4_morris.csv", "forecaster_eval.csv"):
        p = os.path.join(RES, name)
        if os.path.exists(p):
            st.subheader(name); st.dataframe(pd.read_csv(p).round(3), hide_index=True)
