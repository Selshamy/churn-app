"""Telecom Customer Analysis and Churn Prediction - Streamlit GUI.

Run with:  streamlit run app.py
Expects customers.csv in the same folder (or upload it from the sidebar).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Telecom churn analysis", page_icon="📶", layout="wide")

DEFAULT_PATH = Path(__file__).parent / "customers.csv"
REQUIRED = [
    "customer_id", "age", "gender", "governorate", "tenure_months",
    "contract_type", "plan", "payment_method", "data_usage_gb",
    "voice_minutes", "sms_count", "support_calls", "late_payments",
    "monthly_bill_egp", "churn",
]
STAY, LEAVE = "#0F766E", "#E4572E"
sns.set_theme(style="whitegrid", context="notebook")

PAGES = [
    "Part 1: Data preparation",
    "Part 2: Exploration",
    "Part 3: Model comparison",
    "Part 4: Results and advice",
    "Try a customer",
    "Extension: Monthly bill",
]


# ---------------------------------------------------------------- data
def load_raw():
    uploaded = st.sidebar.file_uploader("Use a different customers.csv", type="csv")
    if uploaded is not None:
        return pd.read_csv(uploaded), uploaded.name
    if DEFAULT_PATH.exists():
        return pd.read_csv(DEFAULT_PATH), DEFAULT_PATH.name
    return None, None


def churn_to_binary(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    if pd.api.types.is_numeric_dtype(s):
        return (s > 0).astype(int)
    words = {"yes": 1, "y": 1, "true": 1, "1": 1, "churned": 1, "left": 1,
             "no": 0, "n": 0, "false": 0, "0": 0, "stayed": 0, "retained": 0}
    return s.astype(str).str.strip().str.lower().map(words)


@st.cache_data(show_spinner=False)
def prepare(raw: pd.DataFrame):
    """Clean the data and return (clean_df, list of plain-language steps)."""
    df = raw.copy()
    steps = []

    dups = int(df.duplicated().sum())
    df = df.drop_duplicates()
    steps.append(f"Removed {dups} duplicate row(s)." if dups else "No duplicate rows found.")

    df["churn"] = churn_to_binary(df["churn"])
    bad = int(df["churn"].isna().sum())
    if bad:
        df = df.dropna(subset=["churn"])
        steps.append(f"Dropped {bad} row(s) where churn was missing or unreadable.")
    df["churn"] = df["churn"].astype(int)
    steps.append("Converted churn to 0 (stayed) and 1 (left).")

    num_cols = [c for c in df.select_dtypes("number").columns if c != "churn"]
    cat_cols = [c for c in df.columns if c not in num_cols + ["churn"]]
    filled = []
    for c in num_cols:
        n = int(df[c].isna().sum())
        if n:
            df[c] = df[c].fillna(df[c].median())
            filled.append(f"{c} ({n}, median)")
    for c in cat_cols:
        n = int(df[c].isna().sum())
        if n:
            df[c] = df[c].fillna(df[c].mode().iloc[0])
            filled.append(f"{c} ({n}, most frequent value)")
    steps.append(
        "Filled missing values: " + ", ".join(filled) + "." if filled else "No missing values to fill."
    )
    return df.reset_index(drop=True), steps


def add_tenure_group(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["tenure_group"] = pd.cut(
        out["tenure_months"],
        bins=[-np.inf, 12, 24, 48, np.inf],
        labels=["0-12 months", "13-24 months", "25-48 months", "49+ months"],
    )
    return out


# ---------------------------------------------------------------- models
@st.cache_resource(show_spinner="Training both models...")
def train(df: pd.DataFrame, tree_depth: int):
    X = pd.get_dummies(df.drop(columns=["churn", "customer_id"]), drop_first=True).astype(float)
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        "Decision Tree": DecisionTreeClassifier(max_depth=tree_depth, random_state=42),
    }
    rows, preds, importance = [], {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        p = model.predict(X_test)
        preds[name] = p
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, p),
            "Precision": precision_score(y_test, p, zero_division=0),
            "Recall": recall_score(y_test, p, zero_division=0),
            "F1-score": f1_score(y_test, p, zero_division=0),
        })
    importance["Logistic Regression"] = pd.Series(
        np.abs(models["Logistic Regression"][-1].coef_[0]), index=X.columns
    ).sort_values(ascending=False)
    importance["Decision Tree"] = pd.Series(
        models["Decision Tree"].feature_importances_, index=X.columns
    ).sort_values(ascending=False)
    metrics = pd.DataFrame(rows).set_index("Model")
    return {
        "models": models, "metrics": metrics, "preds": preds, "importance": importance,
        "X": X, "y": y, "y_test": y_test, "best": metrics["F1-score"].idxmax(),
        "columns": list(X.columns),
    }


# ---------------------------------------------------------------- helpers
def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def churn_rate_by(df: pd.DataFrame, col: str) -> pd.Series:
    return (df.groupby(col, observed=True)["churn"].mean() * 100).sort_values(ascending=False)


def rate_chart(rates: pd.Series, title: str, xlabel: str):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    sns.barplot(x=rates.index.astype(str), y=rates.values, color=LEAVE, ax=ax)
    ax.set(title=title, xlabel=xlabel, ylabel="Churn rate (%)")
    for i, v in enumerate(rates.values):
        ax.text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.margins(y=0.15)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- pages
def page_data(raw, clean, steps):
    st.header("Understand and prepare the data")
    st.subheader("First five rows")
    st.dataframe(raw.head())

    st.subheader("Size, data types, missing values and duplicates")
    a, b, c = st.columns(3)
    a.metric("Rows", f"{raw.shape[0]:,}")
    b.metric("Columns", raw.shape[1])
    c.metric("Duplicate rows", int(raw.duplicated().sum()))
    st.dataframe(
        pd.DataFrame({
            "column": raw.columns,
            "data type": raw.dtypes.astype(str).values,
            "missing values": raw.isna().sum().values,
        }),
        hide_index=True,
    )

    st.subheader("What was done")
    for s in steps:
        st.markdown(f"- {s}")
    st.caption(f"Clean dataset: {clean.shape[0]:,} rows, {clean.shape[1]} columns.")

    st.subheader("Target and input features")
    features = [c for c in clean.columns if c not in ("churn", "customer_id")]
    st.markdown("**Target (y):** `churn`")
    st.markdown("**Inputs (X):** " + ", ".join(f"`{c}`" for c in features))
    st.caption("customer_id is removed from the inputs because it only identifies a customer.")


def page_explore(df):
    st.header("Explore the data")
    rate = df["churn"].mean() * 100
    a, b, c = st.columns(3)
    a.metric("Churn rate", f"{rate:.1f}%")
    b.metric("Customers who left", f"{int(df['churn'].sum()):,}")
    c.metric("Customers who stayed", f"{int((1 - df['churn']).sum()):,}")
    st.write(f"Out of {len(df):,} customers, **{rate:.1f}%** have left.")

    d = add_tenure_group(df)
    left, right = st.columns(2)

    with left:
        counts = d["contract_type"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.barplot(x=counts.index, y=counts.values, color=STAY, ax=ax)
        ax.set(title="Customers by contract type", xlabel="Contract type", ylabel="Customers")
        fig.tight_layout()
        show(fig)
        top = counts.idxmax()
        st.caption(
            f"Most customers are on a {top} contract ({counts.max() / counts.sum() * 100:.0f}% of all customers)."
        )

    with right:
        by_contract = churn_rate_by(d, "contract_type")
        show(rate_chart(by_contract, "Churn rate by contract type", "Contract type"))
        st.caption(
            f"{by_contract.index[0]} contracts churn the most ({by_contract.iloc[0]:.1f}%), "
            f"and {by_contract.index[-1]} contracts the least ({by_contract.iloc[-1]:.1f}%)."
        )

    with left:
        by_tenure = d.groupby("tenure_group", observed=True)["churn"].mean() * 100
        show(rate_chart(by_tenure, "Churn rate by tenure group", "Tenure group"))
        st.caption(
            f"Churn is highest in the {by_tenure.idxmax()} group ({by_tenure.max():.1f}%) "
            f"and lowest in the {by_tenure.idxmin()} group ({by_tenure.min():.1f}%)."
        )

    with right:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.histplot(d["monthly_bill_egp"], bins=30, kde=True, color=STAY, ax=ax)
        ax.set(title="Distribution of monthly bills", xlabel="Monthly bill (EGP)", ylabel="Customers")
        fig.tight_layout()
        show(fig)
        st.caption(
            f"Bills range from {d['monthly_bill_egp'].min():,.0f} to {d['monthly_bill_egp'].max():,.0f} EGP; "
            f"the median is {d['monthly_bill_egp'].median():,.0f} EGP."
        )

    st.subheader("Look at another feature")
    cats = [c for c in d.select_dtypes(exclude="number").columns if c != "customer_id"]
    pick = st.selectbox("Churn rate by", cats, index=cats.index("plan") if "plan" in cats else 0)
    rates = churn_rate_by(d, pick)
    show(rate_chart(rates, f"Churn rate by {pick}", pick))


def page_models(df, res, depth):
    st.header("Build and compare two models")
    st.write(
        "Churn is the target. Categorical columns are encoded with `get_dummies`. "
        "The data is split 80% training and 20% testing with `random_state=42`."
    )
    X = res["X"]
    n_test = len(res["y_test"])
    a, b, c = st.columns(3)
    a.metric("Training rows", f"{len(X) - n_test:,}")
    b.metric("Testing rows", f"{n_test:,}")
    c.metric("Input columns after encoding", X.shape[1])

    st.subheader("Results on the test set")
    m = res["metrics"]
    st.dataframe(
        m.style.format("{:.3f}").highlight_max(axis=0, color="#CDEBE7"),
    )
    best = res["best"]
    st.success(f"Best model by F1-score: **{best}** ({m.loc[best, 'F1-score']:.3f}).")

    with st.expander("What the four measures mean"):
        st.markdown(
            "- **Accuracy:** share of all customers predicted correctly.\n"
            "- **Precision:** of the customers predicted to leave, the share who really left.\n"
            "- **Recall:** of the customers who really left, the share the model caught.\n"
            "- **F1-score:** one number that balances precision and recall."
        )
    st.caption(f"Decision tree depth is set to {depth} in the sidebar. Logistic Regression uses scaled inputs.")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    m.plot(kind="bar", ax=ax, color=["#1F2937", STAY, "#D9A441", LEAVE], rot=0)
    ax.set(title="Model comparison", xlabel="Model", ylabel="Score", ylim=(0, 1.05))
    ax.legend(loc="lower right", ncol=4, fontsize=8)
    fig.tight_layout()
    show(fig)


def risk_facts(df):
    """Plain-language facts used to write the recommendations."""
    d = add_tenure_group(df)
    contract = churn_rate_by(d, "contract_type")
    tenure = d.groupby("tenure_group", observed=True)["churn"].mean() * 100
    gaps = {}
    for col in ("support_calls", "late_payments"):
        stayed = d.loc[d.churn == 0, col].mean()
        left = d.loc[d.churn == 1, col].mean()
        gaps[col] = (left, stayed, left / stayed if stayed else np.inf)
    worst_col = max(gaps, key=lambda k: gaps[k][2])
    return contract, tenure, worst_col, gaps[worst_col]


def page_results(df, res):
    st.header("Understand and communicate the results")
    best = res["best"]
    st.subheader(f"Confusion matrix: {best}")
    cm = confusion_matrix(res["y_test"], res["preds"][best])
    left, right = st.columns([1, 1])
    with left:
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ConfusionMatrixDisplay(cm, display_labels=["Stayed", "Left"]).plot(
            ax=ax, cmap="Blues", colorbar=False
        )
        ax.set(title=f"Confusion matrix ({best})", xlabel="Predicted", ylabel="Actual")
        fig.tight_layout()
        show(fig)
    tn, fp, fn, tp = cm.ravel()
    with right:
        st.markdown("**Correct predictions**")
        st.markdown(
            f"- {tp} customers who left were flagged as likely to leave. The company can act on them.\n"
            f"- {tn} customers who stayed were predicted to stay. No effort is wasted on them."
        )
        st.markdown("**Incorrect predictions**")
        st.markdown(
            f"- {fn} customers who left were missed. These are lost customers the company never saw coming.\n"
            f"- {fp} customers who stayed were flagged as leaving. The company may spend offers on people who would have stayed."
        )

    st.subheader("Features the model relies on most")
    imp = res["importance"][best]
    fig, ax = plt.subplots(figsize=(7, 4))
    top10 = imp.head(10)[::-1]
    ax.barh(top10.index, top10.values, color=[STAY if i < 7 else LEAVE for i in range(10)])
    ax.set(title=f"Top 10 features ({best})", xlabel="Importance", ylabel="Feature")
    fig.tight_layout()
    show(fig)
    st.caption("The three highlighted bars are the most important features.")

    X, y = res["X"], res["y"]
    for feat in imp.head(3).index:
        left_avg = X.loc[y == 1, feat].mean()
        stay_avg = X.loc[y == 0, feat].mean()
        direction = "higher" if left_avg > stay_avg else "lower"
        st.markdown(
            f"- **`{feat}`**: customers who left average {left_avg:.2f}, customers who stayed average "
            f"{stay_avg:.2f}. Leaving is linked with {direction} values of this feature. "
            "For a yes/no column, the average is the share of customers in that group."
        )

    st.subheader("Recommendations")
    contract, tenure, col, (left_avg, stay_avg, _) = risk_facts(df)
    label = col.replace("_", " ")
    st.markdown(
        f"1. **Move customers to longer contracts.** {contract.index[0]} contracts have the highest churn "
        f"({contract.iloc[0]:.1f}%) against {contract.iloc[-1]:.1f}% on {contract.index[-1]}. "
        "Offer a discount or free upgrade to switch.\n"
        f"2. **Look after new customers.** Churn is {tenure.max():.1f}% for the {tenure.idxmax()} group and "
        f"{tenure.min():.1f}% for the {tenure.idxmin()} group. Add check-ins and a welcome offer early on.\n"
        f"3. **Act on {label}.** Customers who left averaged {left_avg:.2f} {label} against {stay_avg:.2f} "
        "for those who stayed. Reach out after the first signs, such as a repeat complaint or a missed payment."
    )


def page_predict(df, res):
    st.header("Try a customer")
    st.write("Enter a customer's details to see how likely the model thinks they are to leave.")
    name = st.radio("Model", list(res["models"]), index=list(res["models"]).index(res["best"]), horizontal=True)
    feats = df.drop(columns=["customer_id", "churn"])
    values = {}
    cols = st.columns(3)
    for i, c in enumerate(feats.columns):
        with cols[i % 3]:
            if pd.api.types.is_numeric_dtype(feats[c]):
                lo, hi = feats[c].min(), feats[c].max()
                if pd.api.types.is_integer_dtype(feats[c]):
                    values[c] = st.number_input(c, int(lo), int(hi), int(feats[c].median()))
                else:
                    values[c] = st.number_input(
                        c, float(lo), float(hi), float(round(feats[c].median(), 2))
                    )
            else:
                values[c] = st.selectbox(c, sorted(feats[c].unique()))
    if st.button("Predict churn risk", type="primary"):
        row = pd.get_dummies(pd.DataFrame([values]))
        row = row.reindex(columns=res["columns"], fill_value=0).astype(float)
        p = float(res["models"][name].predict_proba(row)[0, 1])
        level = "High" if p >= 0.6 else "Medium" if p >= 0.3 else "Low"
        a, b = st.columns(2)
        a.metric("Chance of leaving", f"{p * 100:.0f}%")
        b.metric("Risk level", level)
        st.progress(min(max(p, 0.0), 1.0))


def page_regression(df):
    st.header("Extension: predict the monthly bill")
    st.write("A simple Linear Regression predicts `monthly_bill_egp` from `data_usage_gb`.")
    X = df[["data_usage_gb"]]
    y = df["monthly_bill_egp"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    lr = LinearRegression().fit(X_tr, y_tr)
    r2 = r2_score(y_te, lr.predict(X_te))
    a, b, c = st.columns(3)
    a.metric("Slope (EGP per GB)", f"{lr.coef_[0]:.2f}")
    b.metric("Intercept (EGP)", f"{lr.intercept_:.2f}")
    c.metric("R² on test data", f"{r2:.3f}")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(X, y, s=14, alpha=0.4, color=STAY, label="Customers")
    xs = np.linspace(X.min().iloc[0], X.max().iloc[0], 100).reshape(-1, 1)
    ax.plot(xs, lr.predict(pd.DataFrame(xs, columns=["data_usage_gb"])), color=LEAVE, lw=2.5, label="Regression line")
    ax.set(title="Monthly bill vs data usage", xlabel="Data usage (GB)", ylabel="Monthly bill (EGP)")
    ax.legend()
    fig.tight_layout()
    show(fig)
    strength = "a strong" if r2 > 0.6 else "a moderate" if r2 > 0.3 else "only a weak"
    st.write(
        f"Each extra GB of data goes with about **{lr.coef_[0]:.2f} EGP** more on the monthly bill. "
        f"Data usage explains {r2 * 100:.0f}% of the differences in bills, which is {strength} relationship."
    )


# ---------------------------------------------------------------- main
def main():
    st.title("Telecom customer analysis and churn prediction")
    st.sidebar.header("Navigate")
    page = st.sidebar.radio("Page", PAGES, label_visibility="collapsed")
    raw, source = load_raw()

    if raw is None:
        st.info("Put customers.csv next to app.py, or upload it from the sidebar.")
        st.stop()

    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        st.error(
            f"{source} does not look like the churn dataset. Missing columns: {', '.join(missing)}."
        )
        st.write("Columns found:", ", ".join(raw.columns))
        st.stop()

    clean, steps = prepare(raw)
    depth = st.sidebar.slider("Decision tree depth", 2, 12, 5)
    st.sidebar.caption(f"Data: {source}")
    res = train(clean, depth)

    if page == PAGES[0]:
        page_data(raw, clean, steps)
    elif page == PAGES[1]:
        page_explore(clean)
    elif page == PAGES[2]:
        page_models(clean, res, depth)
    elif page == PAGES[3]:
        page_results(clean, res)
    elif page == PAGES[4]:
        page_predict(clean, res)
    else:
        page_regression(clean)


main()
