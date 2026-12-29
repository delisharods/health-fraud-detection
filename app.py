import altair as alt
import pandas as pd
import streamlit as st
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from xgboost import XGBClassifier

st.set_page_config(page_title="InSure fraud review", layout="wide")

BLUE, RED, GREEN = "#1f6fc9", "#e23636", "#22c55e"
st.markdown("""<style>
.block-container {padding-top: 3rem; max-width: 1200px;}
[class*="st-key-card"] {background: #fff; border-radius: 12px; box-shadow: 0 4px 20px -2px rgba(190,210,235,.35);}
.brand {display:flex; gap:12px; align-items:center; margin-bottom:8px;}
.logo {width:40px; height:40px; border-radius:10px; display:grid; place-items:center; color:#fff; font-size:22px;
       background:linear-gradient(135deg,#1f6fc9,#42d7d7);}
.brand b {font-size:18px;} .brand small {display:block; opacity:.6;}
.stat {display:flex; justify-content:space-between; align-items:flex-start;}
.stat span {color:#6c7a8d; font-size:14px;} .stat strong {display:block; font-size:30px; color:#1d2530;}
.stat i {font-style:normal; width:34px; height:34px; border-radius:9px; display:grid; place-items:center; font-weight:700;}
</style>""", unsafe_allow_html=True)


def card(name):
    return st.container(border=True, key=f"card_{name}")


def stat(col, label, value, icon, color):
    with col, card(label.replace(" ", "_")):
        st.markdown(f'<div class="stat"><div><span>{label}</span><strong>{value}</strong></div>'
                    f'<i style="color:{color};background:{color}1a">{icon}</i></div>', unsafe_allow_html=True)


def parse_dates(s):
    """Read ISO dates (2009-04-12) as they are, anything else as day first."""
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    return iso if iso.notna().mean() > 0.9 else pd.to_datetime(s, dayfirst=True, errors="coerce")


def aggregate(df, prefix, with_duration):
    df = df.copy()
    df["amt"] = pd.to_numeric(df["InscClaimAmtReimbursed"], errors="coerce").fillna(0)
    out = df.groupby("Provider")["amt"].agg(["sum", "mean", "count"])
    out.columns = [f"{prefix}_ClaimSum", f"{prefix}_ClaimMean", f"{prefix}_ClaimCount"]
    if with_duration:
        days = (parse_dates(df["ClaimEndDt"]) - parse_dates(df["ClaimStartDt"])).dt.days.fillna(0)
        out[f"{prefix}_ClaimDurMean"] = days.groupby(df["Provider"]).mean()
    return out


def build_model():
    # SMOTE sits inside the pipeline, so it only ever sees training rows
    return Pipeline([
        ("smote", SMOTE(random_state=42)),
        ("xgb", XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=5,
                              random_state=42, eval_metric="logloss")),
    ])


@st.cache_data(show_spinner="Training the model…")
def run(providers_file, inpatient_file, outpatient_file):
    providers = pd.read_csv(providers_file)
    ip = pd.read_csv(inpatient_file, dtype=str)
    op = pd.read_csv(outpatient_file, dtype=str)
    feats = aggregate(ip, "IP", True).join(aggregate(op, "OP", False), how="outer").fillna(0)
    df = feats.reset_index().merge(providers[["Provider", "PotentialFraud"]], on="Provider")
    df["PotentialFraud"] = df["PotentialFraud"].map({"Yes": 1, "No": 0})
    df = df.dropna(subset=["PotentialFraud"])
    X, y = df[feats.columns], df["PotentialFraud"].astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    test_proba = build_model().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    # Each provider is scored by a model that did not train on it
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    df["Risk"] = cross_val_predict(build_model(), X, y, cv=folds, method="predict_proba")[:, 1]
    final = build_model().fit(X, y)
    importance = pd.Series(final.named_steps["xgb"].feature_importances_, index=X.columns)
    claims = pd.concat([ip[["Provider", "ClaimStartDt"]], op[["Provider", "ClaimStartDt"]]])
    claims["Month"] = parse_dates(claims["ClaimStartDt"]).dt.to_period("M").dt.to_timestamp()
    monthly = claims.dropna().groupby(["Provider", "Month"]).size().rename("Claims").reset_index()
    return df, y_te.to_numpy(), test_proba, importance, len(providers), monthly


with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">∿</div><div><b>InSure</b>'
                '<small>Fraud Detection</small></div></div>', unsafe_allow_html=True)
    page = st.radio("Page", ["Dashboard", "Review list", "Look up a provider", "Model performance"],
                    label_visibility="collapsed")
    st.divider()
    files = [st.file_uploader(f"{n}.csv", type="csv") for n in ("providers", "inpatient", "outpatient")]
    threshold = st.slider("Flag providers with risk at or above", 0.05, 0.95, 0.50, 0.05)

st.title(page)

if not all(files):
    st.info("Upload the providers, inpatient and outpatient CSV files in the sidebar to start.")
    st.stop()

try:
    df, y_te, test_proba, importance, n_listed, monthly = run(*files)
except (KeyError, ValueError) as e:
    st.error(f"Could not process these files. Check that each CSV is in the right box. Detail: {e}")
    st.stop()

if len(df) < n_listed:
    st.warning(f"Only {len(df):,} of {n_listed:,} providers have claims in these files. "
               "Check that the claim CSVs are complete.")

flagged = df["Risk"] >= threshold
if page == "Dashboard":
    n_flag = int(flagged.sum())
    a, b, c, d = st.columns(4)
    stat(a, "Providers scored", f"{len(df):,}", "☰", BLUE)
    stat(b, "Flagged for review", f"{n_flag:,}", "!", RED)
    stat(c, "Below threshold", f"{len(df) - n_flag:,}", "✓", GREEN)
    stat(d, "Labelled as fraud", f"{int(df['PotentialFraud'].sum()):,}", "⚑", "#f59e0b")

    left, right = st.columns(2)
    with left, card("trend"):
        st.subheader("Monthly claims trend")
        m = monthly[monthly["Provider"].isin(df["Provider"])].copy()
        m["Flagged providers"] = m["Claims"].where(m["Provider"].isin(df.loc[flagged, "Provider"]), 0)
        t = (m.groupby("Month")[["Claims", "Flagged providers"]].sum()
             .rename(columns={"Claims": "All claims"}).reset_index()
             .melt("Month", var_name="Series", value_name="Count"))
        st.altair_chart(alt.Chart(t).mark_line(point=True, interpolate="monotone").encode(
            x=alt.X("yearmonth(Month):T", title=None), y=alt.Y("Count:Q", title=None),
            color=alt.Color("Series:N", scale=alt.Scale(domain=["All claims", "Flagged providers"], range=[BLUE, RED]),
                            legend=alt.Legend(orient="bottom", title=None))
        ).properties(height=300), width="stretch")
    with right, card("split"):
        st.subheader("Provider distribution")
        p = pd.DataFrame({"Status": ["Below threshold", "Flagged"], "Providers": [len(df) - n_flag, n_flag]})
        st.altair_chart(alt.Chart(p).mark_arc().encode(
            theta="Providers:Q", tooltip=["Status", "Providers"],
            color=alt.Color("Status:N", scale=alt.Scale(domain=list(p["Status"]), range=[GREEN, RED]),
                            legend=alt.Legend(orient="bottom", title=None))
        ).properties(height=300), width="stretch")

elif page == "Review list":
    table = df[flagged].sort_values("Risk", ascending=False)
    st.dataframe(table, hide_index=True,
                 column_config={"Risk": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
    st.download_button("Download review list", table.to_csv(index=False), "flagged_providers.csv")

elif page == "Look up a provider":
    pid = st.selectbox("Provider ID", df.sort_values("Risk", ascending=False)["Provider"])
    row = df[df["Provider"] == pid].iloc[0]
    st.metric("Risk score", f"{row['Risk']:.2f}")
    compare = pd.DataFrame({"This provider": row[importance.index],
                            "Typical (median)": df[importance.index].median()})
    st.dataframe(compare.astype(float).round(1))

else:
    pred = (test_proba >= threshold).astype(int)
    st.write(f"Measured on {len(y_te):,} real providers held out from training.")
    st.metric("ROC-AUC", f"{roc_auc_score(y_te, test_proba):.3f}")
    report = classification_report(y_te, pred, target_names=["Not fraud", "Fraud"],
                                   output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).T.round(2))
    st.subheader("Confusion matrix")
    st.dataframe(pd.DataFrame(confusion_matrix(y_te, pred, labels=[0, 1]),
                              index=["Actual not fraud", "Actual fraud"],
                              columns=["Predicted not fraud", "Predicted fraud"]))
    st.subheader("What the model relies on")
    st.bar_chart(importance.sort_values())
