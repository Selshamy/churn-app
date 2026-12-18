import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    r2_score,
)

st.set_page_config(
    page_title="Telecom Customer Churn & Analysis GUI",
    page_icon="📡",
    layout="wide",
)

sns.set_theme(style="whitegrid")


@st.cache_data
def load_raw_data(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    raw_rows, raw_cols = df.shape
    dup_count = int(df.duplicated().sum())
    missing_before = df.isnull().sum().to_dict()

    df_clean = df.drop_duplicates().copy()
    if "age" in df_clean.columns:
        df_clean["age"] = df_clean["age"].fillna(df_clean["age"].median())
    if "monthly_bill_egp" in df_clean.columns:
        df_clean["monthly_bill_egp"] = df_clean["monthly_bill_egp"].fillna(
            df_clean["monthly_bill_egp"].median()
        )
    if "contract_type" in df_clean.columns and not df_clean["contract_type"].dropna().empty:
        df_clean["contract_type"] = df_clean["contract_type"].fillna(
            df_clean["contract_type"].mode()[0]
        )

    for col in df_clean.select_dtypes(include=[np.number]).columns:
        if df_clean[col].isnull().any():
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    for col in df_clean.select_dtypes(exclude=[np.number]).columns:
        if df_clean[col].isnull().any() and not df_clean[col].dropna().empty:
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

    summary = {
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "dup_count": dup_count,
        "clean_rows": int(df_clean.shape[0]),
        "clean_cols": int(df_clean.shape[1]),
        "missing_before": missing_before,
        "missing_after": int(df_clean.isnull().sum().sum()),
    }
    return df_clean, summary


@st.cache_data
def train_churn_models(df_clean: pd.DataFrame, random_state: int = 42):
    y = (df_clean["churn"].astype(str).str.strip().str.lower().isin(["yes", "1", "true"])).astype(int)
    drop_cols = [c for c in ["churn", "customer_id", "tenure_group"] if c in df_clean.columns]
    X_raw = df_clean.drop(columns=drop_cols)
    X = pd.get_dummies(X_raw, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    log_reg = LogisticRegression(max_iter=1000, random_state=random_state)
    log_reg.fit(X_train, y_train)
    y_pred_lr = log_reg.predict(X_test)

    dt_clf = DecisionTreeClassifier(max_depth=5, random_state=random_state)
    dt_clf.fit(X_train, y_train)
    y_pred_dt = dt_clf.predict(X_test)

    comp_df = pd.DataFrame(
        [
            {
                "Model": "Logistic Regression",
                "Accuracy": round(float(accuracy_score(y_test, y_pred_lr)), 4),
                "Precision": round(float(precision_score(y_test, y_pred_lr, zero_division=0)), 4),
                "Recall": round(float(recall_score(y_test, y_pred_lr, zero_division=0)), 4),
                "F1-Score": round(float(f1_score(y_test, y_pred_lr, zero_division=0)), 4),
            },
            {
                "Model": "Decision Tree Classifier",
                "Accuracy": round(float(accuracy_score(y_test, y_pred_dt)), 4),
                "Precision": round(float(precision_score(y_test, y_pred_dt, zero_division=0)), 4),
                "Recall": round(float(recall_score(y_test, y_pred_dt, zero_division=0)), 4),
                "F1-Score": round(float(f1_score(y_test, y_pred_dt, zero_division=0)), 4),
            },
        ]
    )

    lr_imp = pd.Series(np.abs(log_reg.coef_[0]), index=X.columns).sort_values(ascending=False)
    dt_imp = pd.Series(dt_clf.feature_importances_, index=X.columns).sort_values(ascending=False)

    return {
        "X": X,
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred_lr": y_pred_lr,
        "y_pred_dt": y_pred_dt,
        "comp_df": comp_df,
        "log_reg": log_reg,
        "dt_clf": dt_clf,
        "lr_imp": lr_imp,
        "dt_imp": dt_imp,
    }


st.title("📡 Telecom Customer Analysis & Churn Prediction")
st.caption("Interactive Streamlit Capstone Application — Parts 1–4 & Optional Monthly Bill Extension (`random_state=42`)")

with st.sidebar:
    st.header("Dataset & Controls")
    uploaded_file = st.file_uploader("Upload customers.csv (optional)", type=["csv"])
    default_path = "customers.csv"
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
    else:
        raw_df = load_raw_data(default_path)

    df_clean, prep_summary = clean_data(raw_df)

    st.markdown("---")
    st.subheader("Exploratory Filters")
    if "contract_type" in df_clean.columns:
        contracts = sorted(df_clean["contract_type"].dropna().unique().tolist())
        selected_contracts = st.multiselect("Contract Type", contracts, default=contracts)
    else:
        selected_contracts = None

    if "governorate" in df_clean.columns:
        govs = sorted(df_clean["governorate"].dropna().unique().tolist())
        selected_govs = st.multiselect("Governorate", govs, default=govs)
    else:
        selected_govs = None

filtered_df = df_clean.copy()
if selected_contracts:
    filtered_df = filtered_df[filtered_df["contract_type"].isin(selected_contracts)]
if selected_govs:
    filtered_df = filtered_df[filtered_df["governorate"].isin(selected_govs)]

if filtered_df.empty:
    st.warning("No rows match the selected sidebar filters. Showing full cleaned dataset instead.")
    filtered_df = df_clean.copy()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Data Preparation",
        "2. Exploratory Analysis",
        "3. Churn Models",
        "4. Results & Recommendations",
        "Optional: Bill Regression",
    ]
)

# --- TAB 1: Data Preparation ---
with tab1:
    st.header("Part 1 — Understand and Prepare the Data")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Rows", prep_summary["raw_rows"])
    c2.metric("Columns", prep_summary["raw_cols"])
    c3.metric("Duplicates Removed", prep_summary["dup_count"])
    c4.metric("Clean Rows", prep_summary["clean_rows"])

    st.subheader("1.1 First Five Rows of Raw Dataset")
    st.dataframe(raw_df.head(5), use_container_width=True)

    st.subheader("1.2 Data Types & Missing Values Before Cleaning")
    info_df = pd.DataFrame(
        {
            "Data Type": raw_df.dtypes.astype(str),
            "Missing Before": raw_df.isnull().sum(),
        }
    )
    st.dataframe(info_df, use_container_width=True)

    st.subheader("1.3 & 1.4 Cleaning Steps & Feature Separation")
    st.markdown(
        "- **Duplicates & Missing Values:** Removed exact duplicate rows and imputed missing numeric values (`age`, `monthly_bill_egp`) using the **median** and missing categorical values (`contract_type`) using the **mode**.\n"
        "- **Target & Feature Exclusion:** Separated `churn` as the prediction target and excluded `customer_id` from input features `X`."
    )
    st.info(f"Remaining missing values after cleaning: **{prep_summary['missing_after']}**")

# --- TAB 2: Exploratory Data Analysis ---
with tab2:
    st.header("Part 2 — Explore the Data")
    churn_series = filtered_df["churn"].astype(str).str.strip().str.lower().isin(["yes", "1", "true"])
    churn_rate = float(churn_series.mean() * 100)

    m1, m2, m3 = st.columns(3)
    m1.metric("Overall Churn Rate", f"{churn_rate:.2f}%")
    m2.metric("Customers in View", len(filtered_df))
    m3.metric(
        "Average Monthly Bill (EGP)",
        f"{filtered_df['monthly_bill_egp'].mean():.2f}" if "monthly_bill_egp" in filtered_df.columns else "N/A",
    )

    col_a, col_b = st.columns(2)

    with col_a:
        fig1, ax1 = plt.subplots(figsize=(6.5, 4))
        order = ["Month-to-Month", "One Year", "Two Year"]
        present_order = [c for c in order if c in filtered_df["contract_type"].unique()]
        sns.countplot(
            data=filtered_df,
            x="contract_type",
            order=present_order if present_order else None,
            palette="Blues_d",
            ax=ax1,
        )
        ax1.set_title("Number of Customers by Contract Type")
        ax1.set_xlabel("Contract Type")
        ax1.set_ylabel("Number of Customers")
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)
        st.caption("Month-to-Month contracts make up the largest share of customers compared to One-Year and Two-Year plans.")

    with col_b:
        fig2, ax2 = plt.subplots(figsize=(6.5, 4))
        churn_by_contract = (
            filtered_df.assign(churn_num=churn_series.astype(float))
            .groupby("contract_type")["churn_num"]
            .mean()
            * 100
        )
        if present_order:
            churn_by_contract = churn_by_contract.reindex(present_order)
        sns.barplot(x=churn_by_contract.index, y=churn_by_contract.values, palette="Reds_d", ax=ax2)
        ax2.set_title("Churn Rate (%) by Contract Type")
        ax2.set_xlabel("Contract Type")
        ax2.set_ylabel("Churn Rate (%)")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)
        st.caption("Month-to-Month subscribers churn at a substantially higher rate than customers on annual or two-year contracts.")

    col_c, col_d = st.columns(2)

    with col_c:
        bins = [0, 12, 24, 36, 60]
        labels = ["0-12 Months", "13-24 Months", "25-36 Months", "37-60 Months"]
        tenure_grouped = pd.cut(filtered_df["tenure_months"], bins=bins, labels=labels, include_lowest=True)
        churn_by_tenure = (
            filtered_df.assign(churn_num=churn_series.astype(float), tenure_group=tenure_grouped)
            .groupby("tenure_group", observed=False)["churn_num"]
            .mean()
            * 100
        )
        fig3, ax3 = plt.subplots(figsize=(6.5, 4))
        sns.barplot(x=churn_by_tenure.index.astype(str), y=churn_by_tenure.values, palette="Purples_d", ax=ax3)
        ax3.set_title("Churn Rate (%) by Tenure Group")
        ax3.set_xlabel("Tenure Group")
        ax3.set_ylabel("Churn Rate (%)")
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)
        st.caption("Newer customers in their first 12 months show higher churn than longer-tenured subscribers.")

    with col_d:
        fig4, ax4 = plt.subplots(figsize=(6.5, 4))
        sns.histplot(data=filtered_df, x="monthly_bill_egp", bins=30, kde=True, color="teal", ax=ax4)
        ax4.set_title("Distribution of Monthly Bills (EGP)")
        ax4.set_xlabel("Monthly Bill (EGP)")
        ax4.set_ylabel("Number of Customers")
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)
        st.caption("Monthly bills cluster across usage tiers, reflecting differences across customer service plans.")

# --- TAB 3: Build & Compare Models ---
with tab3:
    st.header("Part 3 — Build a Churn Prediction Model")
    st.markdown(
        "Target `churn` is encoded as `0` / `1`, categorical columns are encoded with `pd.get_dummies(..., drop_first=True)`, "
        "and the dataset is split **80% training / 20% testing** with `random_state=42` (`customer_id` excluded)."
    )

    model_bundle = train_churn_models(df_clean, random_state=42)
    st.subheader("3.5 Model Performance Comparison")
    st.dataframe(model_bundle["comp_df"], use_container_width=True, hide_index=True)

# --- TAB 4: Results & Recommendations ---
with tab4:
    st.header("Part 4 — Understand and Communicate the Results")
    model_bundle = train_churn_models(df_clean, random_state=42)
    comp_df = model_bundle["comp_df"]

    lr_f1 = float(comp_df.loc[comp_df["Model"] == "Logistic Regression", "F1-Score"].iloc[0])
    dt_f1 = float(comp_df.loc[comp_df["Model"] == "Decision Tree Classifier", "F1-Score"].iloc[0])

    if lr_f1 >= dt_f1:
        best_name = "Logistic Regression"
        best_preds = model_bundle["y_pred_lr"]
        top_feats = model_bundle["lr_imp"].head(3)
    else:
        best_name = "Decision Tree Classifier"
        best_preds = model_bundle["y_pred_dt"]
        top_feats = model_bundle["dt_imp"].head(3)

    left_col, right_col = st.columns([1, 1.2])

    with left_col:
        st.subheader(f"4.1 Confusion Matrix — {best_name}")
        cm = confusion_matrix(model_bundle["y_test"], best_preds)
        fig_cm, ax_cm = plt.subplots(figsize=(5.2, 4.2))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Stayed (0)", "Churned (1)"])
        disp.plot(ax=ax_cm, cmap="Blues", colorbar=False)
        ax_cm.set_title(f"Confusion Matrix — {best_name}")
        plt.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with right_col:
        st.subheader("4.2 Correct vs. Incorrect Predictions (Plain Language)")
        st.markdown(
            "- **Correct Predictions:** True Positives correctly flag customers who will leave so the company can offer retention support in time; True Negatives correctly identify customers who will stay without spending retention budget unnecessarily.\n"
            "- **Incorrect Predictions:** False Positives flag loyal customers as likely to churn (wasting retention outreach/discounts), while False Negatives miss at-risk customers who end up churning without intervention."
        )

        st.subheader("4.3 Top Three Important Features")
        for feat, val in top_feats.items():
            st.markdown(f"- **`{feat}`** (magnitude: `{val:.4f}`)")

    st.subheader("4.4 Practical Customer Retention Recommendations")
    st.markdown(
        "1. **Contract Upgrade Incentives:** Offer discounted monthly rates or bonus data/minutes for Month-to-Month customers who switch to One-Year or Two-Year contracts.\n"
        "2. **First-Year Onboarding & Check-Ins:** Reach out proactively to customers within their first 12 months with setup tips, plan check-ins, and early loyalty perks.\n"
        "3. **Support & Billing Friction Reduction:** Follow up after repeat support calls and provide due-date reminders or auto-pay benefits to reduce late payments."
    )

# --- TAB 5: Optional Extension ---
with tab5:
    st.header("Optional Extension — Monthly Bill Prediction")
    st.markdown("Simple Linear Regression predicting `monthly_bill_egp` from `data_usage_gb` (`80/20` split, `random_state=42`).")

    X_reg = df_clean[["data_usage_gb"]]
    y_reg = df_clean["monthly_bill_egp"]
    X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
        X_reg, y_reg, test_size=0.20, random_state=42
    )

    lin_reg = LinearRegression()
    lin_reg.fit(X_reg_train, y_reg_train)
    y_reg_pred = lin_reg.predict(X_reg_test)

    r1, r2_col, r3 = st.columns(3)
    r1.metric("Slope (EGP / GB)", f"{lin_reg.coef_[0]:.2f}")
    r2_col.metric("Intercept (EGP)", f"{lin_reg.intercept_:.2f}")
    r3.metric("Test R² Score", f"{r2_score(y_reg_test, y_reg_pred):.4f}")

    fig_reg, ax_reg = plt.subplots(figsize=(7.5, 4.5))
    ax_reg.scatter(X_reg_test["data_usage_gb"], y_reg_test, alpha=0.35, color="steelblue", label="Actual Data")
    x_line = np.linspace(X_reg["data_usage_gb"].min(), X_reg["data_usage_gb"].max(), 100).reshape(-1, 1)
    ax_reg.plot(x_line, lin_reg.predict(x_line), color="crimson", linewidth=2, label="Regression Line")
    ax_reg.set_title("Monthly Bill vs. Data Usage (Linear Regression)")
    ax_reg.set_xlabel("Data Usage (GB)")
    ax_reg.set_ylabel("Monthly Bill (EGP)")
    ax_reg.legend()
    plt.tight_layout()
    st.pyplot(fig_reg)
    plt.close(fig_reg)

    st.caption(
        "The upward-sloping line shows that higher data usage corresponds to a higher monthly bill, "
        "while points scattered around the line reflect differences in base plan tiers and voice/SMS usage."
    )