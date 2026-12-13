# Hypertension Patterns Explorer - a decision-support and EDUCATION tool for UK primary care staff.
# It describes patterns in a dataset of 5,000 patients. It is NOT a diagnostic or risk-prediction tool.
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Hypertension Patterns Explorer", page_icon="🩺", layout="wide")

# ------------------------------------------------------------------ constants
DATA_FILE = "hypertension_clean.csv"      # produced by the notebook (Section 5)

# Friendly name -> column, and the order categories should appear in
FACTORS = {
    "Age group": "Age_Group", "Gender": "Gender", "Family history of hypertension": "Family_History_HTN",
    "Weight group (BMI)": "BMI_Category", "Waist measurement risk": "High_Waist_Risk",
    "Salt intake": "Salt_Intake", "Physical activity": "Physical_Activity", "Alcohol": "Alcohol_Consumption",
    "Stress level": "Stress_Level", "Smoking": "Smoking_Status", "Sleep duration": "Sleep_Band",
    "Fasting glucose band": "Glucose_Band", "Kidney function (eGFR)": "Kidney_Function",
}
ORDERS = {
    "Age_Group": ["18-29", "30-44", "45-59", "60-74", "75+"],
    "Gender": ["Female", "Male"], "Family_History_HTN": ["No", "Yes"],
    "BMI_Category": ["Underweight", "Healthy", "Overweight", "Obese"], "High_Waist_Risk": ["No", "Yes"],
    "Salt_Intake": ["Low", "Normal", "High", "Very High"],
    "Physical_Activity": ["Active", "Moderate", "Light", "Sedentary"],
    "Alcohol_Consumption": ["None/blank", "Occasional", "Moderate", "Heavy"],
    "Stress_Level": ["Low", "Moderate", "High", "Very High"], "Smoking_Status": ["Never", "Former", "Current"],
    "Sleep_Band": ["<5 h", "5-5.9 h", "6-6.9 h", "7-7.9 h", "8+ h"],
    "Glucose_Band": ["Normal (<5.5)", "High risk (5.5-6.9)", "Diabetic range (7.0+)"],
    "Kidney_Function": ["Normal (90+)", "Mildly reduced (60-89)", "Reduced (eGFR <60)"],
    "Lifestyle_Score_Band": ["Lowest risk (0-4)", "Lower-mid (5-6)", "Higher-mid (7-8)", "Highest risk (9+)"],
}
NUMERIC = {"Age (years)": "Age", "BMI": "BMI", "Waist (cm)": "Waist_Circumference_cm",
           "Fasting glucose (mmol/L)": "Glucose_mmol_L", "Cholesterol (mmol/L)": "Cholesterol_mmol_L",
           "Kidney function (eGFR)": "eGFR", "Sleep (hours)": "Sleep_Hours", "Pulse pressure (mmHg)": "Pulse_Pressure"}
ORANGE, GREY, BLUE = "#e8833a", "#9aa5b1", "#2c6fbb"


# ------------------------------------------------------------------ data and helpers
@st.cache_data
def load_data():
    data = pd.read_csv(DATA_FILE)
    data["Lifestyle_Score_Band"] = pd.cut(data["Lifestyle_Risk_Score"], bins=[-1, 4, 6, 8, 99],
                                          labels=ORDERS["Lifestyle_Score_Band"]).astype(str)
    return data

def wilson(k, n, z=1.96):
    # 95% Wilson confidence interval for a proportion
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h

def rate_table(data, col, outcome, by=None):
    keys = [col] if by is None else [by, col]
    g = data.groupby(keys, observed=True)[outcome].agg(["sum", "count"]).reset_index()
    g.columns = keys + ["cases", "n"]
    g["rate"] = g["cases"] / g["n"] * 100
    ci = [wilson(k, n) for k, n in zip(g["cases"], g["n"])]
    g["lo"] = [c[0] * 100 for c in ci]; g["hi"] = [c[1] * 100 for c in ci]
    return g

def cramers_v(data, col, outcome):
    tab = pd.crosstab(data[col], data[outcome])
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return np.nan
    exp = np.outer(tab.sum(axis=1), tab.sum(axis=0)) / tab.values.sum()
    chi2 = ((tab.values - exp) ** 2 / exp).sum()
    return float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))

def bar_with_ci(t, col, overall, min_n, title):
    # Bar chart of rate with 95% CI; bars for groups smaller than min_n are greyed out
    t = t.copy()
    t[col] = pd.Categorical(t[col], categories=ORDERS[col], ordered=True)
    t = t.sort_values(col)
    colours = [BLUE if n >= min_n else "#c9ced4" for n in t["n"]]
    fig = go.Figure(go.Bar(
        x=t[col].astype(str), y=t["rate"], marker_color=colours,
        error_y=dict(type="data", symmetric=False, array=t["hi"] - t["rate"], arrayminus=t["rate"] - t["lo"]),
        customdata=np.stack([t["n"], t["cases"], t["lo"], t["hi"]], axis=-1),
        hovertemplate="<b>%{x}</b><br>Rate: %{y:.1f}%<br>Patients: %{customdata[0]} (%{customdata[1]} with hypertension)"
                      "<br>95% CI: %{customdata[2]:.1f}% to %{customdata[3]:.1f}%<extra></extra>"))
    fig.add_hline(y=overall, line_dash="dash", line_color="red", annotation_text=f"all selected patients: {overall:.0f}%")
    fig.update_layout(title=title, yaxis_title="Hypertension rate (%)", xaxis_title="", yaxis_range=[0, 100],
                      margin=dict(t=60, b=20), height=420)
    return fig, t

def describe_gap(t, col):
    ok = t[t["n"] >= 30].dropna(subset=["rate"])
    if len(ok) < 2:
        return "Too few patients in some groups to compare."
    hi, lo = ok.loc[ok["rate"].idxmax()], ok.loc[ok["rate"].idxmin()]
    return (f"Highest rate: **{hi[col]}** ({hi['rate']:.0f}%, {int(hi['n'])} patients). "
            f"Lowest rate: **{lo[col]}** ({lo['rate']:.0f}%, {int(lo['n'])} patients). "
            f"Gap: {hi['rate'] - lo['rate']:.0f} percentage points.")


# ------------------------------------------------------------------ load
try:
    df_all = load_data()
except FileNotFoundError:
    st.error(f"Could not find **{DATA_FILE}**. Run the notebook first (Section 5 saves it) and put the file next to app.py.")
    st.stop()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🩺 Hypertension Patterns Explorer")
st.sidebar.warning("Educational tool. It shows patterns in a group of 5,000 patients. "
                   "It cannot diagnose or predict hypertension for any individual.")
definition = st.sidebar.radio(
    "How is hypertension defined?",
    ["UK clinic threshold (140/90 mmHg)", "US threshold used in the dataset (130/80 mmHg)"],
    help="UK guidance (NICE NG136) uses 140/90 in clinic, then confirms with home or ambulatory monitoring. "
         "The dataset's own label uses the lower US threshold of 130/80, so it flags many more patients.")
OUTCOME = "Hypertension_UK_Enc" if definition.startswith("UK") else "Hypertension_Enc"
LABEL = "UK 140/90" if definition.startswith("UK") else "US 130/80"

st.sidebar.markdown("### Focus on a group")
age_sel = st.sidebar.multiselect("Age group", ORDERS["Age_Group"], default=ORDERS["Age_Group"])
sex_sel = st.sidebar.multiselect("Gender", ORDERS["Gender"], default=ORDERS["Gender"])
fh_sel = st.sidebar.radio("Family history of hypertension", ["Everyone", "Yes only", "No only"], horizontal=True)
min_n = st.sidebar.slider("Smallest group to trust", 10, 100, 30, 5,
                          help="Groups with fewer patients than this are greyed out or hidden because their rates are unreliable.")

df = df_all[df_all["Age_Group"].isin(age_sel) & df_all["Gender"].isin(sex_sel)]
if fh_sel == "Yes only":
    df = df[df["Family_History_HTN"] == "Yes"]
elif fh_sel == "No only":
    df = df[df["Family_History_HTN"] == "No"]
if len(df) < min_n:
    st.warning("Too few patients match these filters. Widen the selection in the sidebar.")
    st.stop()
overall = df[OUTCOME].mean() * 100
st.sidebar.metric("Patients in this view", f"{len(df):,}", f"{len(df)/len(df_all)*100:.0f}% of all patients", delta_color="off")

st.title("Hypertension patterns in our patient population")
st.caption(f"Hypertension defined as: **{LABEL}**. All figures update with the sidebar choices.")

tab1, tab2, tab3, tab4 = st.tabs(["1 · Data Overview", "2 · Interactive Visualisation",
                                  "3 · Family history & lifestyle", "4 · About & limitations"])

# ------------------------------------------------------------------ tab 1
with tab1:
    st.subheader("Section 1: Data Overview - what is our patient population like?")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Patients", f"{len(df):,}")
    c2.metric(f"With hypertension ({LABEL})", f"{overall:.0f}%")
    q1, med, q3 = df["Age"].quantile([0.25, 0.5, 0.75])
    c3.metric("Median age", f"{med:.0f}", f"middle half {q1:.0f}-{q3:.0f}", delta_color="off")
    c4.metric("Women", f"{(df['Gender'] == 'Female').mean() * 100:.0f}%")
    c5.metric("Family history", f"{(df['Family_History_HTN'] == 'Yes').mean() * 100:.0f}%")
    st.caption("The 'median' is the middle patient when everyone is lined up by age. It is used instead of the average "
               "because it is not pulled around by a few very old or very young patients.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Who has hypertension, by age?**")
        t = rate_table(df, "Age_Group", OUTCOME)
        fig, _ = bar_with_ci(t, "Age_Group", overall, min_n, "Hypertension rate by age group")
        st.plotly_chart(fig, key="ov_age")
        st.caption("Each bar is the percentage of patients in that age group with hypertension. "
                   "Whiskers show the range we are 95% confident the true rate lies in. The red line is the average for everyone shown.")
    with right:
        st.markdown("**How is blood pressure spread across patients?**")
        stage_col = "UK_BP_Stage" if LABEL == "UK 140/90" else "BP_Category"
        order = (["Below 140/90", "Stage 1 (140/90+)", "Stage 2 (160/100+)", "Severe (180/120+)"] if stage_col == "UK_BP_Stage"
                 else ["Normal", "Elevated", "Stage 1 Hypertension", "Stage 2 Hypertension"])
        counts = df[stage_col].value_counts().reindex(order).fillna(0).reset_index()
        counts.columns = ["Stage", "Patients"]
        fig = px.bar(counts, x="Stage", y="Patients", color_discrete_sequence=["#2a9d8f"])
        fig.update_layout(height=420, margin=dict(t=30, b=20), xaxis_title="")
        st.plotly_chart(fig, key="ov_stage")
        st.caption("Patients grouped by blood pressure stage. Staging follows NICE (UK) or the American heart associations (US).")

    with st.expander("Data quality: what was done to the data and why"):
        st.markdown(
            "- **Blank alcohol answers (27% of patients)** were kept as their own group, **'None/blank'**: there was no 'none' option, and these patients had a lower hypertension rate than every drinking group. We cannot tell whether they do not drink or did not answer.\n"
            "- **Small gaps in other measurements (under 4%)** were filled with the middle value (median) because it is not distorted by extreme values.\n"
            "- **Unusual but possible values** (for example very high glucose) were **kept**, because they may be real high-risk patients.\n"
            "- **No duplicates** were found.\n"
            "- **US units converted to UK units** (glucose, cholesterol, creatinine) and kidney function (eGFR) was calculated, so values match what a UK lab report shows.\n"
            "- **Blood pressure itself is not used to explain hypertension**, because the label is calculated directly from the readings.")

# ------------------------------------------------------------------ tab 2
with tab2:
    st.subheader("Section 2: Interactive Visualisation - explore what goes with hypertension")
    mode = st.radio("What would you like to do?", ["Compare one factor", "Compare two factors together", "Compare a measurement"],
                    horizontal=True)

    if mode == "Compare one factor":
        name = st.selectbox("Choose a factor", list(FACTORS), index=list(FACTORS).index("Physical activity"))
        col = FACTORS[name]
        t = rate_table(df, col, OUTCOME)
        fig, ts = bar_with_ci(t, col, overall, min_n, f"Hypertension rate by {name.lower()}")
        st.plotly_chart(fig, key="ex_one")
        st.markdown(describe_gap(ts, col))
        st.caption("How to read: taller bars mean a higher percentage of patients in that group have hypertension. "
                   "Grey bars have too few patients to trust. This shows association, not cause: groups also differ in age and other factors.")
        with st.expander("See the numbers"):
            show = ts[[col, "n", "cases", "rate", "lo", "hi"]].rename(columns={
                col: name, "n": "Patients", "cases": "With hypertension", "rate": "Rate %", "lo": "95% CI low", "hi": "95% CI high"})
            st.dataframe(show.round(1), hide_index=True)

    elif mode == "Compare two factors together":
        c1, c2 = st.columns(2)
        a = c1.selectbox("Down the side", list(FACTORS), index=list(FACTORS).index("Age group"))
        b = c2.selectbox("Across the top", list(FACTORS), index=list(FACTORS).index("Physical activity"))
        if a == b:
            st.info("Pick two different factors.")
        else:
            ca, cb = FACTORS[a], FACTORS[b]
            t = rate_table(df, cb, OUTCOME, by=ca)
            piv = t.pivot(index=ca, columns=cb, values="rate").reindex(index=ORDERS[ca], columns=ORDERS[cb])
            cnt = t.pivot(index=ca, columns=cb, values="n").reindex(index=ORDERS[ca], columns=ORDERS[cb])
            masked = piv.where(cnt >= min_n)
            text = masked.round(0).astype("Int64").astype(str) + "%<br>n=" + cnt.fillna(0).astype(int).astype(str)
            text = text.where(cnt >= min_n, "n=" + cnt.fillna(0).astype(int).astype(str) + "<br>too few")
            fig = go.Figure(go.Heatmap(z=masked.values, x=ORDERS[cb], y=ORDERS[ca], text=text.values, texttemplate="%{text}",
                                       colorscale="Reds", zmin=0, zmax=100, colorbar=dict(title="Rate %")))
            fig.update_layout(title=f"Hypertension rate: {a.lower()} and {b.lower()}", height=480, margin=dict(t=60, b=20))
            st.plotly_chart(fig, key="ex_two")
            st.caption("Each square is a group of patients who share both characteristics. Darker red = higher hypertension rate. "
                       "Squares with too few patients are left pale. Use this to see whether two factors add up, for example age and inactivity.")

    else:
        name = st.selectbox("Choose a measurement", list(NUMERIC), index=0)
        col = NUMERIC[name]
        d = df.assign(Status=np.where(df[OUTCOME] == 1, "Hypertension", "No hypertension"))
        fig = px.box(d, x="Status", y=col, color="Status", points="outliers",
                     color_discrete_map={"Hypertension": ORANGE, "No hypertension": GREY},
                     category_orders={"Status": ["No hypertension", "Hypertension"]})
        fig.update_layout(height=450, showlegend=False, yaxis_title=name, xaxis_title="", margin=dict(t=30, b=20))
        st.plotly_chart(fig, key="ex_meas")
        med = d.groupby("Status")[col].median()
        st.markdown(f"Middle (median) value: **{med.get('No hypertension', np.nan):.1f}** without hypertension vs "
                    f"**{med.get('Hypertension', np.nan):.1f}** with hypertension.")
        st.caption("How to read: the box holds the middle half of patients and the line inside is the middle value (median). "
                   "Dots are unusual values. If the two boxes barely overlap, the measurement differs a lot between groups.")

# ------------------------------------------------------------------ tab 3
with tab3:
    st.subheader("If hypertension runs in the family, do habits still matter?")
    st.markdown("This view compares patients **with** and **without** a family history. It ignores the 'Family history' choice in the sidebar "
                "but respects the other filters.")
    base = df_all[df_all["Age_Group"].isin(age_sel) & df_all["Gender"].isin(sex_sel)]
    r = rate_table(base, "Family_History_HTN", OUTCOME).set_index("Family_History_HTN")
    if {"Yes", "No"} <= set(r.index):
        m1, m2, m3 = st.columns(3)
        m1.metric("With family history", f"{r.loc['Yes', 'rate']:.0f}%", f"{int(r.loc['Yes', 'n'])} patients", delta_color="off")
        m2.metric("Without family history", f"{r.loc['No', 'rate']:.0f}%", f"{int(r.loc['No', 'n'])} patients", delta_color="off")
        m3.metric("Gap", f"{r.loc['Yes', 'rate'] - r.loc['No', 'rate']:.0f} points", f"{r.loc['Yes', 'rate'] / max(r.loc['No', 'rate'], 0.1):.1f}x as high", delta_color="off")

    fname = st.selectbox("Choose a habit or measurement to compare", [k for k in FACTORS if k not in ("Family history of hypertension", "Gender", "Age group")],
                         index=3, key="fh_factor")
    fcol = FACTORS[fname]
    t = rate_table(base, fcol, OUTCOME, by="Family_History_HTN")
    fig = go.Figure()
    for lvl, colour, label in [("No", GREY, "No family history"), ("Yes", ORANGE, "Family history")]:
        s = t[t["Family_History_HTN"] == lvl].set_index(fcol).reindex(ORDERS[fcol])
        fig.add_bar(x=ORDERS[fcol], y=s["rate"], name=label, marker_color=colour,
                    error_y=dict(type="data", symmetric=False, array=(s["hi"] - s["rate"]).fillna(0), arrayminus=(s["rate"] - s["lo"]).fillna(0)),
                    customdata=np.stack([s["n"].fillna(0)], axis=-1),
                    hovertemplate="<b>%{x}</b><br>Rate: %{y:.1f}%<br>Patients: %{customdata[0]:.0f}<extra>" + label + "</extra>")
    fig.update_layout(barmode="group", yaxis_title="Hypertension rate (%)", yaxis_range=[0, 100], height=430,
                      title=f"{fname}: patients with and without a family history", margin=dict(t=60, b=20))
    st.plotly_chart(fig, key="fam_habit")
    st.caption("If both colours rise or fall together across the groups, the habit matters whether or not hypertension runs in the family. "
               "If the orange bar in the healthiest group is lower than the grey bar in the least healthy group, a healthier habit is linked with a lower rate "
               "even with a family history. This shows association, not proof that changing a habit lowers blood pressure.")

    st.markdown("#### Lifestyle score: do healthy habits add up?")
    base2 = base.copy()
    t2 = rate_table(base2, "Lifestyle_Score_Band", OUTCOME, by="Family_History_HTN")
    fig2 = go.Figure()
    for lvl, colour, label in [("No", GREY, "No family history"), ("Yes", ORANGE, "Family history")]:
        s = t2[t2["Family_History_HTN"] == lvl].set_index("Lifestyle_Score_Band").reindex(ORDERS["Lifestyle_Score_Band"])
        fig2.add_scatter(x=ORDERS["Lifestyle_Score_Band"], y=s["rate"], mode="lines+markers", name=label, line=dict(color=colour, width=3),
                         customdata=np.stack([s["n"].fillna(0)], axis=-1),
                         hovertemplate="<b>%{x}</b><br>Rate: %{y:.1f}%<br>Patients: %{customdata[0]:.0f}<extra>" + label + "</extra>")
    fig2.update_layout(yaxis_title="Hypertension rate (%)", yaxis_range=[0, 100], height=400, margin=dict(t=30, b=20),
                       xaxis_title="Lifestyle risk score (salt, activity, alcohol, stress and smoking combined)")
    st.plotly_chart(fig2, key="fam_score")
    st.caption("The lifestyle score adds up the risk level of five habits with equal weight. It is a simple summary for discussion, not a validated clinical score.")

    st.markdown("#### Which factors separate high and low rates most?")
    fh_only = st.checkbox("Look only at patients with a family history", value=True)
    pool = base[base["Family_History_HTN"] == "Yes"] if fh_only else base
    cand = {k: v for k, v in FACTORS.items() if v != "Family_History_HTN"}
    rk = pd.Series({k: cramers_v(pool, v, OUTCOME) for k, v in cand.items()}).dropna().sort_values()
    fig3 = px.bar(rk, orientation="h", color_discrete_sequence=[ORANGE if fh_only else BLUE])
    fig3.update_layout(height=450, showlegend=False, xaxis_title="Strength of link with hypertension (0 = none, 1 = perfect)",
                       yaxis_title="", margin=dict(t=20, b=20))
    st.plotly_chart(fig3, key="fam_rank")
    st.caption("Longer bar = that factor separates patients with and without hypertension more strongly. Age is large partly because blood pressure rises with age; it cannot be changed, so look at the others for ideas to discuss.")

# ------------------------------------------------------------------ tab 4
with tab4:
    st.subheader("About this tool")
    st.markdown("""
**Purpose.** To help GPs and practice nurses see patterns in hypertension across a group of 5,000 anonymised patients, and to support conversations about risk and prevention. It is an education and exploration tool.

**What it is not.** It is **not** a diagnostic tool and does not predict anything for an individual. A diagnosis of hypertension needs repeated clinic readings and home or ambulatory monitoring (NICE NG136). Anyone worried about their own blood pressure should speak to a GP or pharmacist.

**How to read the charts.** Rates are percentages of patients in a group with hypertension. Whiskers are 95% confidence intervals: long whiskers mean few patients and less certainty. Greyed-out groups are too small to trust.

**The two definitions.** The dataset labels hypertension at 130/80 mmHg (US guideline). UK guidance uses 140/90 in clinic. Switching the definition in the sidebar changes how many patients are counted, but the main patterns are similar.

**Limitations**
- A one-time snapshot: it shows association, not cause or change over time.
- The data come from the United States, so they may not match a UK practice population.
- Hypertension here is defined from blood pressure readings in the dataset, without the out-of-office confirmation UK guidance requires.
- Family history is yes/no only: no age of onset, number of relatives or which relative.
- No ethnicity or height is recorded, so ethnicity-specific BMI and waist thresholds and waist-to-height ratio cannot be used.
- Lifestyle answers are probably self-reported, and blank alcohol answers (27%) are shown as a separate 'None/blank' group because we cannot tell whether they mean no alcohol or no answer.
- The lifestyle score gives equal weight to each habit and is not validated.
- Some groups are small; the charts mark these.

**Sources.** NICE NG136 (hypertension); Whelton et al. (2018) ACC/AHA guideline; Niiranen et al. (2017); Liu et al. (2026). Full references are in the notebook.
""")
