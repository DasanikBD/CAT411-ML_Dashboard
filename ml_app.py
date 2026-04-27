"""
app.py — ML Bridge Damage Prediction Dashboard
CAT411 Capstone · Northridge 1994
Author: Sirisha Kedarsetty
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="ML Bridge Damage Prediction — Northridge 1994",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0F172A 0%, #1A1035 50%, #0F172A 100%);
        color: #E2E8F0;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #21295C 0%, #0F172A 100%);
        border-right: 1px solid #4C1D95;
    }
    [data-testid="stSidebar"] * { color: #E2E8F0 !important; }
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #1E1B4B, #1E293B);
        border: 1px solid #7C3AED;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 15px rgba(124,58,237,0.2);
    }
    [data-testid="metric-container"] label {
        color: #A78BFA !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #C4B5FD !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }
    h1 { color: #F1F5F9 !important; font-weight: 800 !important; }
    h2, h3 { color: #DDD6FE !important; }
    hr { border-color: #4C1D95 !important; opacity: 0.4; }
    [data-testid="stDownloadButton"] button {
        background: linear-gradient(135deg, #5B21B6, #7C3AED) !important;
        color: white !important; border: none !important;
        border-radius: 8px !important; font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        background: #1E1B4B; border-radius: 8px;
        border: 1px solid #4C1D95;
    }
    .stTabs [aria-selected="true"] {
        color: #C4B5FD !important;
        background: #5B21B6 !important;
        border-radius: 6px !important;
    }
</style>
""", unsafe_allow_html=True)

# ── Load data ────────────────────────────────────────────────────
@st.cache_data
def load_data():
    base = Path(__file__).parent
    summary   = pd.read_csv(base / "ml_summary.csv")
    bridges   = pd.read_csv(base / "ml_bridges.csv")
    long_df   = pd.read_csv(base / "ml_long.csv")
    feat_imp  = pd.read_csv(base / "ml_feature_importance.csv")
    priority  = pd.read_csv(base / "ml_repair_priority.csv")
    return summary, bridges, long_df, feat_imp, priority

summary, bridges, long_df, feat_imp, priority = load_data()
s = summary.iloc[0]

# ── Colour maps ──────────────────────────────────────────────────
DS_COLORS = {
    "none"     : "#64748B",
    "slight"   : "#EAB308",
    "moderate" : "#F97316",
    "extensive": "#EF4444",
    "complete" : "#7F1D1D",
}
CAT_COLORS = {
    "Safe"               : "#22C55E",
    "Needs Repair"       : "#EAB308",
    "Needs Closure"      : "#F97316",
    "Needs Replacement"  : "#EF4444",
}

# ── Sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:1rem 0;'>
        <div style='font-size:2.5rem;'>🤖</div>
        <div style='font-size:1.1rem; font-weight:800; color:#F1F5F9;
                    letter-spacing:0.05em;'>ML DAMAGE PREDICTION</div>
        <div style='font-size:0.75rem; color:#A78BFA; margin-top:4px;'>
            Northridge 1994 · 2,008 Bridges
        </div>
    </div>
    <hr style='border-color:#4C1D95; opacity:0.4;'/>
    """, unsafe_allow_html=True)

    model_sel = st.radio("**Select ML Model**", ["Random Forest (RF)", "MLP Neural Network"])
    model_key = "RF" if "Random Forest" in model_sel else "MLP"

    st.markdown("<hr style='border-color:#4C1D95; opacity:0.4;'/>", unsafe_allow_html=True)
    st.markdown("**Model Performance**")
    acc_key = f"{model_key}_Overall_Acc"
    dmg_key = f"{model_key}_Damaged_Acc"
    st.markdown(f"""
    <div style='background:rgba(91,33,182,0.2); border:1px solid #4C1D95;
                border-radius:8px; padding:10px; font-size:0.9rem; line-height:1.9;'>
        Overall Accuracy: <b style='color:#C4B5FD'>{s[acc_key]}%</b><br>
        Damaged Accuracy: <b style='color:#C4B5FD'>{s[dmg_key]}%</b><br>
        Missed Damaged:   <b style='color:#F87171'>{s[f"{model_key}_Missed"]}</b><br>
        False Alarms:     <b style='color:#FBBF24'>{s[f"{model_key}_False_Alarms"]}</b>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#4C1D95; opacity:0.4;'/>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.75rem; color:#475569; text-align:center;'>
        CAT411 Capstone · Lehigh University<br>
        Spring 2026 · Sirisha Kedarsetty
    </div>
    """, unsafe_allow_html=True)

# ── Title ────────────────────────────────────────────────────────
st.markdown(f"""
<div style='padding:1.5rem 0 0.5rem 0;'>
    <h1 style='margin:0; font-size:2.2rem;
               background: linear-gradient(90deg, #C4B5FD, #818CF8);
               -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
        ML Bridge Damage Prediction — {model_sel}
    </h1>
    <p style='color:#64748B; margin:4px 0 0 0; font-size:0.9rem;'>
        Northridge 1994 Earthquake &nbsp;·&nbsp; 2,008 bridges &nbsp;·&nbsp;
        Random Forest vs MLP Neural Network
    </p>
</div>
<hr style='border-color:#4C1D95; opacity:0.3; margin:0.8rem 0;'/>
""", unsafe_allow_html=True)

# ── KPI Cards ────────────────────────────────────────────────────
k1,k2,k3,k4,k5,k6 = st.columns(6)
k1.metric("Total Bridges",       f"{int(s['Total_Bridges']):,}")
k2.metric("Observed Damaged",    f"{int(s['Observed_Damaged'])}")
k3.metric(f"{model_key} Predicted Damaged", f"{int(s[f'{model_key}_Predicted_Damaged'])}")
k4.metric("Overall Accuracy",    f"{s[f'{model_key}_Overall_Acc']}%")
k5.metric("Damaged Accuracy",    f"{s[f'{model_key}_Damaged_Acc']}%")
k6.metric("Missed Damaged",      f"{int(s[f'{model_key}_Missed'])}")

st.markdown("<hr style='border-color:#4C1D95; opacity:0.2; margin:0.8rem 0;'/>",
            unsafe_allow_html=True)

# ── TABS ─────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🗺 Damage Map",
    "📊 Model Comparison",
    "🔧 Repair Priority",
    "📈 Feature Importance",
    "📋 Bridge Table"
])

# ══════════════════════════════════════════════════════════════
# TAB 1 — Damage Map
# ══════════════════════════════════════════════════════════════
with tab1:
    col_map, col_right = st.columns([3, 2])

    with col_map:
        view_opt = st.radio("Show damage state from:",
                            ["Observed", model_key], horizontal=True)
        ds_col   = "Observed_DS" if view_opt == "Observed" else f"{model_key}_DS"

        fig_map = px.scatter_mapbox(
            bridges, lat="Latitude", lon="Longitude",
            color=ds_col,
            color_discrete_map=DS_COLORS,
            category_orders={ds_col: ["none","slight","moderate","extensive","complete"]},
            hover_name="Structure_ID",
            hover_data={"Latitude":False,"Longitude":False,
                        "HWB_Class":True,"Year_Built":True,
                        "Sa_1s_g":":.3f",ds_col:True},
            zoom=9, center={"lat":34.2,"lon":-118.5},
            mapbox_style="carto-darkmatter", height=500,
            labels={ds_col:"Damage State","Sa_1s_g":"Sa(1.0s)"}
        )
        fig_map.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            margin={"r":0,"t":0,"l":0,"b":0},
            legend=dict(bgcolor="rgba(15,23,42,0.8)",
                        bordercolor="#4C1D95", borderwidth=1,
                        font=dict(color="#E2E8F0")),
            legend_title_text="Damage State"
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with col_right:
        st.markdown("### Damage State Distribution")
        DS_ORDER = ["none","slight","moderate","extensive","complete"]
        obs_counts = bridges["Observed_DS"].value_counts().reindex(DS_ORDER, fill_value=0)
        ml_counts  = bridges[f"{model_key}_DS"].value_counts().reindex(DS_ORDER, fill_value=0)
        n = len(bridges)

        fig_ds = go.Figure()
        fig_ds.add_trace(go.Bar(
            name="Observed",
            x=[d.capitalize() for d in DS_ORDER],
            y=[obs_counts[ds]/n*100 for ds in DS_ORDER],
            marker_color="#22C55E", opacity=0.85
        ))
        fig_ds.add_trace(go.Bar(
            name=model_key,
            x=[d.capitalize() for d in DS_ORDER],
            y=[ml_counts[ds]/n*100 for ds in DS_ORDER],
            marker_color="#A78BFA", opacity=0.85
        ))
        fig_ds.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(30,27,75,0.5)",
            font=dict(color="#E2E8F0"),
            barmode="group", height=220,
            yaxis_title="% of Bridges",
            yaxis_gridcolor="#2D1B69",
            xaxis_gridcolor="#2D1B69",
            legend=dict(orientation="h",y=1.12,bgcolor="rgba(0,0,0,0)"),
            margin=dict(t=10,b=40,l=50,r=10)
        )
        st.plotly_chart(fig_ds, use_container_width=True)

        st.markdown("### Prediction Accuracy")
        correct_col = f"{model_key}_Correct"
        correct = bridges[correct_col].sum()
        wrong   = len(bridges) - correct
        fig_pie = go.Figure(go.Pie(
            labels=["Correct", "Incorrect"],
            values=[correct, wrong],
            hole=0.55,
            marker_colors=["#7C3AED","#374151"],
            textfont=dict(color="#E2E8F0")
        ))
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
            height=200,
            showlegend=True,
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#E2E8F0")),
            margin=dict(t=10,b=10,l=10,r=10),
            annotations=[dict(text=f"{s[f'{model_key}_Overall_Acc']}%",
                              x=0.5,y=0.5,font_size=22,
                              font_color="#C4B5FD",showarrow=False)]
        )
        st.plotly_chart(fig_pie, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 2 — Model Comparison
# ══════════════════════════════════════════════════════════════
with tab2:
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### RF vs MLP — Accuracy Metrics")
        metrics = ["Overall Acc","Damaged Acc"]
        rf_vals  = [s["RF_Overall_Acc"], s["RF_Damaged_Acc"]]
        mlp_vals = [s["MLP_Overall_Acc"], s["MLP_Damaged_Acc"]]
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(name="Random Forest", x=metrics, y=rf_vals,
                                  marker_color="#7C3AED", opacity=0.9,
                                  text=[f"{v}%" for v in rf_vals], textposition="outside",
                                  textfont=dict(color="#E2E8F0")))
        fig_bar.add_trace(go.Bar(name="MLP", x=metrics, y=mlp_vals,
                                  marker_color="#38BDF8", opacity=0.9,
                                  text=[f"{v}%" for v in mlp_vals], textposition="outside",
                                  textfont=dict(color="#E2E8F0")))
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(30,27,75,0.5)",
            font=dict(color="#E2E8F0"),
            barmode="group", height=300,
            yaxis_title="Accuracy (%)", yaxis_range=[0,105],
            yaxis_gridcolor="#2D1B69",
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#E2E8F0")),
            margin=dict(t=10,b=40,l=50,r=10)
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_b:
        st.markdown("### Repair Category — Observed vs RF vs MLP")
        cats = ["Safe","Needs Repair","Needs Closure","Needs Replacement"]
        obs_c = [s["Obs_Safe"],s["Obs_Needs_Repair"],s["Obs_Needs_Closure"],s["Obs_Needs_Replacement"]]
        rf_c  = [s["RF_Safe"], s["RF_Needs_Repair"], s["RF_Needs_Closure"], s["RF_Needs_Replacement"]]
        mlp_c = [s["MLP_Safe"],s["MLP_Needs_Repair"],s["MLP_Needs_Closure"],s["MLP_Needs_Replacement"]]
        fig_cat = go.Figure()
        fig_cat.add_trace(go.Bar(name="Observed", x=cats, y=obs_c,
                                  marker_color="#22C55E", opacity=0.85))
        fig_cat.add_trace(go.Bar(name="RF",       x=cats, y=rf_c,
                                  marker_color="#7C3AED", opacity=0.85))
        fig_cat.add_trace(go.Bar(name="MLP",      x=cats, y=mlp_c,
                                  marker_color="#38BDF8", opacity=0.85))
        fig_cat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(30,27,75,0.5)",
            font=dict(color="#E2E8F0"),
            barmode="group", height=300,
            yaxis_title="Number of Bridges",
            yaxis_gridcolor="#2D1B69",
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#E2E8F0")),
            margin=dict(t=10,b=60,l=50,r=10)
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    # Comparison image from Sirisha
    st.markdown("### ML Comparison Plot")
    from PIL import Image
    img_path = Path(__file__).parent / "ml_comparison_plot.png"
    if img_path.exists():
        img = Image.open(img_path)
        st.image(img, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 3 — Repair Priority
# ══════════════════════════════════════════════════════════════
with tab3:
    col_p1, col_p2 = st.columns([2,3])

    with col_p1:
        st.markdown("### Priority Level Summary")
        pri_col = f"{model_key}_Priority"
        pri_counts = priority[pri_col].value_counts().sort_index()
        labels = {0:"P0 — No action",1:"P1 — Monitor",
                  2:"P2 — Repair",3:"P3 — Close",4:"P4 — Replace"}
        colors = ["#22C55E","#84CC16","#EAB308","#F97316","#EF4444"]
        fig_pri = go.Figure(go.Bar(
            x=[labels.get(i,str(i)) for i in pri_counts.index],
            y=pri_counts.values,
            marker_color=colors[:len(pri_counts)],
            text=pri_counts.values, textposition="outside",
            textfont=dict(color="#E2E8F0")
        ))
        fig_pri.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(30,27,75,0.5)",
            font=dict(color="#E2E8F0"),
            height=320, yaxis_title="Number of Bridges",
            yaxis_gridcolor="#2D1B69",
            margin=dict(t=10,b=80,l=50,r=10), showlegend=False
        )
        st.plotly_chart(fig_pri, use_container_width=True)

    with col_p2:
        st.markdown("### High Priority Bridges — Map")
        high_pri = priority[priority[f"{model_key}_Priority"] >= 3].copy()
        if len(high_pri) > 0:
            fig_hp = px.scatter_mapbox(
                high_pri, lat="Latitude", lon="Longitude",
                color=f"{model_key}_Repair_Category",
                color_discrete_map=CAT_COLORS,
                hover_name="Structure_ID",
                hover_data={"Latitude":False,"Longitude":False,
                            f"{model_key}_Repair_Action":True,
                            f"{model_key}_Priority":True},
                zoom=9, center={"lat":34.2,"lon":-118.5},
                mapbox_style="carto-darkmatter", height=340,
                labels={f"{model_key}_Repair_Category":"Repair Category"}
            )
            fig_hp.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                margin={"r":0,"t":0,"l":0,"b":0},
                legend=dict(bgcolor="rgba(15,23,42,0.8)",
                            bordercolor="#4C1D95", borderwidth=1,
                            font=dict(color="#E2E8F0"))
            )
            st.plotly_chart(fig_hp, use_container_width=True)
        st.markdown(f"**{len(high_pri)} bridges require closure or replacement** (Priority ≥ 3)")

    # Priority table
    st.markdown("### Repair Priority Table")
    show = priority[priority[f"{model_key}_Priority"] > 0].sort_values(
        f"{model_key}_Priority", ascending=False
    )[['Structure_ID','HWB_Class','Year_Built','Sa_1s_g',
       'Observed_DS',f'{model_key}_DS',
       f'{model_key}_Repair_Category',f'{model_key}_Repair_Action',
       f'{model_key}_Priority']].copy()
    show.columns = ['Bridge ID','HWB','Year','Sa(1s)','Obs DS',
                    f'{model_key} DS','Repair Category','Repair Action','Priority']
    st.dataframe(show, hide_index=True, use_container_width=True, height=300)
    csv = show.to_csv(index=False)
    st.download_button("⬇ Download priority table", csv,
                       f"repair_priority_{model_key}.csv", "text/csv")

# ══════════════════════════════════════════════════════════════
# TAB 4 — Feature Importance
# ══════════════════════════════════════════════════════════════
with tab4:
    col_fi, col_sa = st.columns([2,3])

    with col_fi:
        st.markdown("### RF Feature Importance")
        fi_sorted = feat_imp.sort_values("Importance", ascending=True)
        fig_fi = go.Figure(go.Bar(
            x=fi_sorted["Importance"],
            y=fi_sorted["Feature"],
            orientation="h",
            marker_color="#7C3AED", opacity=0.9,
            text=[f"{v:.3f}" for v in fi_sorted["Importance"]],
            textposition="outside",
            textfont=dict(color="#E2E8F0")
        ))
        fig_fi.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(30,27,75,0.5)",
            font=dict(color="#E2E8F0"),
            height=350, xaxis_title="Importance Score",
            xaxis_gridcolor="#2D1B69",
            margin=dict(t=10,b=40,l=120,r=60), showlegend=False
        )
        st.plotly_chart(fig_fi, use_container_width=True)
        st.markdown(f"**Top feature:** `{feat_imp.nlargest(1,'Importance')['Feature'].values[0]}`"
                    f" with importance {feat_imp['Importance'].max():.3f}")

    with col_sa:
        st.markdown("### Sa(1.0s) vs Damage State")
        fig_sa = px.scatter(
            bridges, x="Sa_1s_g", y="RF_DR",
            color="Observed_DS",
            color_discrete_map=DS_COLORS,
            category_orders={"Observed_DS":["none","slight","moderate","extensive","complete"]},
            hover_name="Structure_ID",
            labels={"Sa_1s_g":"Sa(1.0s) [g]","RF_DR":"RF Damage Ratio",
                    "Observed_DS":"Observed DS"},
            opacity=0.7, height=350
        )
        fig_sa.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(30,27,75,0.5)",
            font=dict(color="#E2E8F0"),
            xaxis_gridcolor="#2D1B69",
            yaxis_gridcolor="#2D1B69",
            legend=dict(bgcolor="rgba(15,23,42,0.8)",
                        bordercolor="#4C1D95",borderwidth=1,
                        font=dict(color="#E2E8F0")),
            margin=dict(t=10,b=40,l=60,r=10)
        )
        st.plotly_chart(fig_sa, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 5 — Full Bridge Table
# ══════════════════════════════════════════════════════════════
with tab5:
    f1, f2 = st.columns(2)
    ds_filter = f1.multiselect("Filter by Observed DS",
                                ["none","slight","moderate","extensive","complete"],
                                default=["none","slight","moderate","extensive","complete"])
    cat_filter = f2.multiselect(f"Filter by {model_key} Repair Category",
                                 list(CAT_COLORS.keys()), default=list(CAT_COLORS.keys()))

    filtered = bridges[
        (bridges["Observed_DS"].isin(ds_filter)) &
        (bridges[f"{model_key}_Repair_Category"].isin(cat_filter))
    ]

    show_cols = ['Structure_ID','HWB_Class','Year_Built','Sa_1s_g',
                 'Observed_DS',f'{model_key}_DS',
                 f'{model_key}_Repair_Category',f'{model_key}_Priority',
                 f'{model_key}_Correct']
    col_rename = {
        'Structure_ID':'Bridge ID','Sa_1s_g':'Sa(1s)',
        'Observed_DS':'Obs DS', f'{model_key}_DS':f'{model_key} DS',
        f'{model_key}_Repair_Category':'Repair Category',
        f'{model_key}_Priority':'Priority',
        f'{model_key}_Correct':'Correct?'
    }

    st.markdown(f"Showing **{len(filtered):,}** bridges")
    st.dataframe(filtered[show_cols].rename(columns=col_rename),
                 hide_index=True, use_container_width=True, height=400)
    csv = filtered[show_cols].rename(columns=col_rename).to_csv(index=False)
    st.download_button("⬇ Download table", csv,
                       f"ml_bridges_{model_key}.csv", "text/csv")

# ── Footer ──────────────────────────────────────────────────────
st.markdown("""
<hr style='border-color:#4C1D95; opacity:0.2; margin-top:2rem;'/>
<div style='text-align:center; color:#334155; font-size:0.78rem; padding:0.5rem 0;'>
    CAT411 Catastrophe Modeling Capstone &nbsp;·&nbsp; Lehigh University &nbsp;·&nbsp;
    ML Models: Random Forest &amp; MLP Neural Network &nbsp;·&nbsp;
    Sirisha Kedarsetty &nbsp;·&nbsp; Spring 2026
</div>
""", unsafe_allow_html=True)
