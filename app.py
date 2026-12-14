"""
Digital Wellbeing & Social Media Use - Mental Health Level Classifier
Programming for Data Science - Term Project (Streamlit classification app)

Workflow: Data Overview -> Visualization -> Pre-processing -> Feature Importance
          -> Random Forest model -> Prediction interface.

All data-dependent steps used by the model (imputation, one-hot encoding,
feature importance / selection) are fitted on the TRAINING set only, inside a
scikit-learn Pipeline, so there is no data leakage.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.stats import chi2_contingency, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title="Social Media Use & Mental Health Classifier",
    page_icon="📱",
    layout="wide",
)
sns.set_theme(style="whitegrid")

DATA_PATH = Path(__file__).parent / "data" / "students_social_media_addiction.csv"
DATASET_URL = "https://www.kaggle.com/datasets/adilshamim8/social-media-addiction-vs-relationships"
RANDOM_STATE = 42
TEST_SIZE = 0.20

TARGET = "Mental_Health_Level"
TARGET_SOURCE = "Mental_Health_Score"
CLASS_ORDER = ["Low", "Medium", "High"]
PALETTE = {"Low": "#d62728", "Medium": "#ff9f1c", "High": "#2ca02c"}

NUMERIC_FEATURES = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Sleep_Hours_Per_Night",
    "Conflicts_Over_Social_Media",
    "Addicted_Score",
]
CATEGORICAL_FEATURES = [
    "Gender",
    "Academic_Level",
    "Most_Used_Platform",
    "Relationship_Status",
    "Affects_Academic_Performance",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
DROPPED = {
    "Student_ID": "pure identifier, carries no information about the student",
    "Country": "110 different values, many with only 1-3 students -> would cause overfitting",
    "Mental_Health_Score": "the target is derived from it, so using it would be target leakage",
}

FEATURE_DESCRIPTIONS = {
    "Age": "Age of the student in years (numeric)",
    "Gender": "Male / Female (categorical)",
    "Academic_Level": "High School / Undergraduate / Graduate (categorical)",
    "Avg_Daily_Usage_Hours": "Average hours per day spent on social media (numeric)",
    "Most_Used_Platform": "Social media platform used most (categorical, 12 platforms)",
    "Affects_Academic_Performance": "Student feels social media hurts their studies: Yes / No (categorical)",
    "Sleep_Hours_Per_Night": "Average sleep duration per night in hours (numeric)",
    "Relationship_Status": "Single / In Relationship / Complicated (categorical)",
    "Conflicts_Over_Social_Media": "Number of conflicts with family/partner caused by social media, 0-5 (numeric)",
    "Addicted_Score": "Self-reported social media addiction score, 1 (low) - 10 (high) (numeric)",
}

# Fixed, domain-based bins (they are NOT learned from the data -> no leakage).
USAGE_BINS = [0, 3, 5, 7, np.inf]
USAGE_LABELS = ["Light (<3h)", "Moderate (3-5h)", "Heavy (5-7h)", "Very heavy (7h+)"]
SLEEP_BINS = [0, 6, 7, 8, np.inf]
SLEEP_LABELS = ["Short (<6h)", "Below rec. (6-7h)", "Recommended (7-8h)", "Long (8h+)"]


# --------------------------------------------------------------------------------------
# Data loading & helpers
# --------------------------------------------------------------------------------------
def make_target(score: pd.Series) -> pd.Series:
    """Fixed, domain-based binning of the 1-10 mental health score into 3 levels."""
    return pd.cut(score, bins=[0, 5, 6, 10], labels=CLASS_ORDER).astype(str)


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df[TARGET] = make_target(df[TARGET_SOURCE])
    return df


@st.cache_data
def get_split():
    """Stratified 80/20 train/test split with a fixed random_state."""
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


def build_pipeline(num_cols, cat_cols, n_estimators=200, max_depth=None) -> Pipeline:
    """Leakage-free pipeline: every step is fitted on the data passed to .fit() (training set)."""
    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), list(num_cols)))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, list(cat_cols)))
    preprocess = ColumnTransformer(transformers)
    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=RANDOM_STATE, n_jobs=1
    )
    return Pipeline([("preprocess", preprocess), ("classifier", model)])


@st.cache_resource
def train_model(features: tuple, n_estimators: int, max_depth):
    X_train, X_test, y_train, y_test = get_split()
    num = [f for f in features if f in NUMERIC_FEATURES]
    cat = [f for f in features if f in CATEGORICAL_FEATURES]
    pipe = build_pipeline(num, cat, n_estimators, max_depth)
    pipe.fit(X_train[list(features)], y_train)  # learns ONLY from the training set
    return pipe


def original_feature_importance(pipe: Pipeline, features) -> pd.DataFrame:
    """Sum the importances of one-hot columns back to their original variable."""
    num = [f for f in features if f in NUMERIC_FEATURES]
    cat = [f for f in features if f in CATEGORICAL_FEATURES]
    owners = list(num)
    if cat:
        encoder = pipe.named_steps["preprocess"].named_transformers_["cat"].named_steps["onehot"]
        for col, cats in zip(cat, encoder.categories_):
            owners += [col] * len(cats)
    imp = pipe.named_steps["classifier"].feature_importances_
    out = pd.DataFrame({"Feature": owners, "Importance": imp}).groupby("Feature", as_index=False).sum()
    return out.sort_values("Importance", ascending=False).reset_index(drop=True)


def show_fig(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def chi_square_input(X: pd.DataFrame) -> pd.DataFrame:
    """Turn every predictor into a categorical variable for the chi-squared test.
    Continuous variables use the fixed domain bins defined above (no leakage)."""
    out = X.copy()
    out["Avg_Daily_Usage_Hours"] = pd.cut(out["Avg_Daily_Usage_Hours"], USAGE_BINS, labels=USAGE_LABELS, right=False)
    out["Sleep_Hours_Per_Night"] = pd.cut(out["Sleep_Hours_Per_Night"], SLEEP_BINS, labels=SLEEP_LABELS, right=False)
    return out.astype(str)


df = load_data()
X_train, X_test, y_train, y_test = get_split()

# --------------------------------------------------------------------------------------
# Sidebar: model settings + performance (always visible beside every tab)
# --------------------------------------------------------------------------------------
st.sidebar.title("📱 Model panel")
st.sidebar.caption("Random Forest settings (the model is re-trained on the training set when you change them).")
n_estimators = st.sidebar.slider("Number of trees (n_estimators)", 50, 500, 200, step=50)
depth_choice = st.sidebar.selectbox("Maximum tree depth (max_depth)", ["None (grow fully)", 4, 6, 8, 10, 15], index=0)
max_depth = None if isinstance(depth_choice, str) else int(depth_choice)

model = train_model(tuple(FEATURES), n_estimators, max_depth)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy
train_accuracy = accuracy_score(y_train, model.predict(X_train))

st.sidebar.subheader("Test-set performance")
c1, c2 = st.sidebar.columns(2)
c1.metric("Accuracy", f"{accuracy:.2%}")
c2.metric("Error rate", f"{error_rate:.2%}")
st.sidebar.caption(
    f"Evaluated on {len(X_test)} unseen test students (20%). "
    f"Training accuracy: {train_accuracy:.2%}."
)
st.sidebar.divider()
st.sidebar.markdown(f"**Dataset:** [Students' Social Media Addiction (Kaggle)]({DATASET_URL})")
st.sidebar.markdown(f"**Rows:** {df.shape[0]} students &nbsp;|&nbsp; **Predictors:** {len(FEATURES)}")

# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------
st.title("📱 Digital Wellbeing: Can Social Media & Sleep Habits Predict a Student's Mental Health Level?")
st.markdown(
    "An end-to-end classification workflow: **explore → visualize → pre-process → select features → "
    "train a Random Forest → predict**. Use the tabs below step by step."
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1️⃣ Data Overview",
        "2️⃣ Data Visualization",
        "3️⃣ Data Pre-processing",
        "4️⃣ Feature Importance & Selection",
        "5️⃣ Classification Model",
        "6️⃣ Make a Prediction",
    ]
)

# ======================================================================================
# TAB 1 - DATA OVERVIEW
# ======================================================================================
with tab1:
    st.header("1. Data Overview")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Problem & why it matters today")
        st.markdown(
            """
Students today spend several hours a day on social media. Research links heavy use, short sleep and
"doom-scrolling" to anxiety, stress and poorer academic outcomes - digital wellbeing has become a real
public-health and education topic (e.g. smartphone bans in schools, screen-time features in iOS/Android).

**Question:** *Based on a student's daily social media use, sleep and related habits, can we classify
their mental health level as **Low**, **Medium** or **High**?*

**Who benefits?**
- **Universities & schools** - early, anonymous screening to point students to counselling or digital-detox programs.
- **Digital health app developers** - a lightweight model that can trigger wellbeing tips inside an app.
- **Students / users** - self-awareness: see how habits like sleep and screen time relate to wellbeing.

⚠️ *This is an educational model, not a medical diagnosis tool.*
"""
        )
    with right:
        st.subheader("Dataset")
        st.markdown(
            f"""
- **Name:** Students' Social Media Addiction (2025)
- **Creator:** Adil Shamim, Kaggle
- **Source:** [{DATASET_URL}]({DATASET_URL})
- **Content:** anonymised survey of students (aged 18-24) from many countries about their social media
  habits, sleep, relationships and wellbeing. No names or personal identifiers.
- **One row = one student** (survey respondent).
"""
        )
        st.info(
            f"**Target variable: `{TARGET}`** (Low / Medium / High).\n\n"
            f"The survey contains a self-rated `{TARGET_SOURCE}` (1 = very poor, 10 = excellent). "
            "We group it into three levels using **fixed** cut-offs: **Low** = 1-5, **Medium** = 6, "
            "**High** = 7-10. `Low` means poor mental health (a student who may need support). "
            f"`{TARGET_SOURCE}` itself is then **removed** from the predictors."
        )

    st.subheader("Data preview")
    st.dataframe(df.head(10), width="stretch")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (students)", df.shape[0])
    c2.metric("Columns (raw)", df.shape[1] - 1)
    c3.metric("Predictors used", len(FEATURES))
    c4.metric("Missing values", int(df.isna().sum().sum()))

    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader("Data types")
        dtypes = pd.DataFrame({"Column": df.columns, "Type": df.dtypes.astype(str).values})
        st.dataframe(dtypes, width="stretch", hide_index=True)
    with c2:
        st.subheader("Summary statistics (numeric)")
        st.dataframe(df.describe().T.round(2), width="stretch")
        st.subheader("Summary statistics (categorical)")
        st.dataframe(df[CATEGORICAL_FEATURES + ["Country", TARGET]].describe().T, width="stretch")

    st.subheader("Target and predictive variables")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Predictive variables (10)**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Predictor": FEATURES,
                    "Type": ["numeric"] * len(NUMERIC_FEATURES) + ["categorical"] * len(CATEGORICAL_FEATURES),
                    "Description": [FEATURE_DESCRIPTIONS[f] for f in FEATURES],
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.markdown("**Columns not used as predictors**")
        for col, why in DROPPED.items():
            st.markdown(f"- `{col}` - {why}")
    with c2:
        st.markdown(f"**Class distribution of `{TARGET}`**")
        counts = df[TARGET].value_counts().reindex(CLASS_ORDER)
        fig, ax = plt.subplots(figsize=(5, 3.6))
        bars = ax.bar(counts.index, counts.values, color=[PALETTE[c] for c in counts.index])
        ax.bar_label(bars, labels=[f"{v} ({v / counts.sum():.0%})" for v in counts.values])
        ax.set_title("Number of students per mental health level")
        ax.set_xlabel("Mental health level")
        ax.set_ylabel("Number of students")
        ax.set_ylim(0, counts.max() * 1.18)
        show_fig(fig)
        st.caption(
            "The three classes are reasonably balanced (29%-40%), so accuracy is a meaningful metric and "
            "no resampling is needed. We still use a *stratified* split to keep these proportions in train and test."
        )

# ======================================================================================
# TAB 2 - DATA VISUALIZATION
# ======================================================================================
with tab2:
    st.header("2. Data Visualization")
    st.caption("Charts are drawn on the whole dataset - exploration does not change the data used by the model.")
    means = df.groupby(TARGET)[NUMERIC_FEATURES].mean().reindex(CLASS_ORDER)
    medians = df.groupby(TARGET)[NUMERIC_FEATURES].median().reindex(CLASS_ORDER)

    # ---- Histogram ----
    st.subheader("2.1 Histogram - daily social media usage")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(
            data=df, x="Avg_Daily_Usage_Hours", hue=TARGET, hue_order=CLASS_ORDER, palette=PALETTE,
            bins=20, multiple="layer", alpha=0.45, kde=True, ax=ax,
        )
        ax.set_title("Distribution of average daily social media usage by mental health level")
        ax.set_xlabel("Average daily usage (hours)")
        ax.set_ylabel("Number of students")
        show_fig(fig)
    with c2:
        u = df["Avg_Daily_Usage_Hours"]
        st.markdown(
            f"""
**What it shows:** how many hours per day students spend on social media, split by mental health level.

**Observation:** usage ranges from {u.min():.1f} to {u.max():.1f} h (mean {u.mean():.1f} h) and is roughly
bell-shaped with only a slight skew ({u.skew():.2f}). The three classes are clearly shifted: students with
**High** mental health use about **{means.loc['High', 'Avg_Daily_Usage_Hours']:.1f} h**, **Medium**
{means.loc['Medium', 'Avg_Daily_Usage_Hours']:.1f} h and **Low** **{means.loc['Low', 'Avg_Daily_Usage_Hours']:.1f} h** per day.

**Meaning for classification:** usage time is a strong separator - especially between *High* and *Low* -
but the *Medium* class overlaps with both, so usage alone will not be enough.
"""
        )

    # ---- Box plot ----
    st.subheader("2.2 Box plot - sleep hours across classes")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(
            data=df, x=TARGET, y="Sleep_Hours_Per_Night", order=CLASS_ORDER, hue=TARGET,
            hue_order=CLASS_ORDER, palette=PALETTE, legend=False, ax=ax,
        )
        ax.set_title("Sleep hours per night by mental health level")
        ax.set_xlabel("Mental health level")
        ax.set_ylabel("Sleep per night (hours)")
        show_fig(fig)
    with c2:
        st.markdown(
            f"""
**What it shows:** the median, the middle 50% (box) and the range of nightly sleep for each class.

**Observation:** median sleep rises steadily from **{medians.loc['Low', 'Sleep_Hours_Per_Night']:.1f} h (Low)**
to {medians.loc['Medium', 'Sleep_Hours_Per_Night']:.1f} h (Medium) and **{medians.loc['High', 'Sleep_Hours_Per_Night']:.1f} h (High)**.
The *High* box barely overlaps with the *Low* box, and only a few points lie outside the whiskers.

**Meaning for classification:** sleep is a powerful predictor: students sleeping less than ~6.5 h are rarely
in the *High* group. Few outliers means no special outlier treatment is needed.
"""
        )

    # ---- Scatter plot ----
    st.subheader("2.3 Scatter plot - usage vs. sleep")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(
            data=df, x="Avg_Daily_Usage_Hours", y="Sleep_Hours_Per_Night", hue=TARGET,
            hue_order=CLASS_ORDER, palette=PALETTE, alpha=0.7, s=35, ax=ax,
        )
        ax.set_title("Daily social media usage vs. sleep, coloured by mental health level")
        ax.set_xlabel("Average daily usage (hours)")
        ax.set_ylabel("Sleep per night (hours)")
        show_fig(fig)
    with c2:
        r = df["Avg_Daily_Usage_Hours"].corr(df["Sleep_Hours_Per_Night"])
        st.markdown(
            f"""
**What it shows:** each dot is a student; position = usage and sleep, colour = mental health level.

**Observation:** there is a strong negative relationship (Pearson r = {r:.2f}): more screen time goes together
with less sleep. *High* (green) students cluster in the upper-left (little usage, long sleep), *Low* (red)
in the lower-right; *Medium* sits in between and mixes with both.

**Meaning for classification:** combining the two variables separates the classes better than either alone,
which suits a tree-based model. Their strong correlation also means they carry partly redundant information.
"""
        )

    # ---- Platform bar chart ----
    st.subheader("2.4 Bar chart - most used platform")
    c1, c2 = st.columns([3, 2])
    with c1:
        ct = pd.crosstab(df["Most_Used_Platform"], df[TARGET]).reindex(columns=CLASS_ORDER)
        ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
        fig, ax = plt.subplots(figsize=(7, 4))
        ct.plot(kind="bar", stacked=True, color=[PALETTE[c] for c in CLASS_ORDER], ax=ax)
        ax.set_title("Mental health level by most used platform")
        ax.set_xlabel("Most used platform")
        ax.set_ylabel("Number of students")
        ax.legend(title="Level")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        show_fig(fig)
    with c2:
        st.markdown(
            """
**What it shows:** for each platform, how many students fall into each mental health level.

**Observation:** Instagram, TikTok and Facebook dominate. TikTok and WhatsApp users are mostly *Low/Medium*,
while LinkedIn, Facebook, LINE and VKontakte users are mostly *High*. Small platforms have few students.

**Meaning for classification:** the platform carries information (perhaps reflecting usage style and
culture), but small groups could make the model memorise rare categories - something to check in Tab 4.
"""
        )

    # ---- Interactive explorer ----
    st.subheader("2.5 Explore any variable yourself")
    c1, c2 = st.columns([1, 3])
    with c1:
        chart_type = st.selectbox("Chart type", ["Box plot", "Histogram", "Scatter plot"])
        var_x = st.selectbox("Numeric variable (x)", NUMERIC_FEATURES, index=4)
        var_y = None
        if chart_type == "Scatter plot":
            var_y = st.selectbox("Numeric variable (y)", [v for v in NUMERIC_FEATURES if v != var_x], index=0)
    with c2:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        if chart_type == "Box plot":
            sns.boxplot(data=df, x=TARGET, y=var_x, order=CLASS_ORDER, hue=TARGET, hue_order=CLASS_ORDER,
                        palette=PALETTE, legend=False, ax=ax)
            ax.set_xlabel("Mental health level")
            ax.set_ylabel(var_x)
            ax.set_title(f"{var_x} by mental health level")
        elif chart_type == "Histogram":
            sns.histplot(data=df, x=var_x, hue=TARGET, hue_order=CLASS_ORDER, palette=PALETTE, bins=15,
                         alpha=0.45, ax=ax)
            ax.set_xlabel(var_x)
            ax.set_ylabel("Number of students")
            ax.set_title(f"Distribution of {var_x} by mental health level")
        else:
            jitter = np.random.default_rng(0).normal(0, 0.08, size=(len(df), 2))
            sns.scatterplot(x=df[var_x] + jitter[:, 0], y=df[var_y] + jitter[:, 1], hue=df[TARGET],
                            hue_order=CLASS_ORDER, palette=PALETTE, alpha=0.6, s=30, ax=ax)
            ax.set_xlabel(var_x)
            ax.set_ylabel(var_y)
            ax.set_title(f"{var_x} vs. {var_y} (small jitter added to show overlapping points)")
        show_fig(fig)
        m = means[var_x]
        st.caption(
            f"Class means of **{var_x}**: Low = {m['Low']:.2f}, Medium = {m['Medium']:.2f}, High = {m['High']:.2f}. "
            + ("Large differences between the means suggest the variable helps to separate the classes."
               if abs(m["Low"] - m["High"]) > 0.5 * df[var_x].std()
               else "The means are close, so this variable alone separates the classes only weakly.")
        )

# ======================================================================================
# TAB 3 - DATA PRE-PROCESSING
# ======================================================================================
with tab3:
    st.header("3. Data Pre-processing")
    st.warning(
        "**Data leakage rule:** techniques are *demonstrated* on the whole dataset here to explain the data. "
        "For modelling (Tabs 4-6) every step that learns from the data (imputer, one-hot encoder, feature "
        "importance) is fitted **only on the training set** inside a scikit-learn `Pipeline`."
    )

    # ---- 3.1 Missing values ----
    st.subheader("3.1 Missing values & duplicates")
    c1, c2 = st.columns([2, 3])
    with c1:
        miss = pd.DataFrame({"Missing values": df.isna().sum(), "Missing %": (df.isna().mean() * 100).round(2)})
        st.dataframe(miss, width="stretch")
    with c2:
        st.success(
            f"**The dataset has no missing values** ({int(df.isna().sum().sum())} in total) and "
            f"**{int(df.drop(columns='Student_ID').duplicated().sum())} fully duplicated rows** (ignoring the ID)."
        )
        st.markdown(
            """
**Duplicates:** the single duplicated answer pattern is kept - two different students can realistically give
identical survey answers, and each row has its own `Student_ID`.

**Decision:** no imputation is needed for the existing data. As a safety net, the model pipeline still
contains a `SimpleImputer` (median for numeric, most frequent value for categorical columns). It is fitted on
the **training set only**, so if a value were ever missing (e.g. a future data update), it would be filled with
a training-set statistic - never with information from the test set.
"""
        )

    # ---- 3.2 Correlation ----
    st.subheader("3.2 Correlation analysis of the numeric variables")
    c1, c2 = st.columns([3, 2])
    corr = df[NUMERIC_FEATURES + [TARGET_SOURCE]].corr()
    with c1:
        fig, ax = plt.subplots(figsize=(7, 5.2))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax,
                    cbar_kws={"label": "Pearson r"})
        ax.set_title("Pearson correlation heatmap (numeric variables)")
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
        show_fig(fig)
    with c2:
        pairs = (
            corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().rename("r").reset_index()
        )
        pairs.columns = ["Variable 1", "Variable 2", "r"]
        pairs = pairs.reindex(pairs["r"].abs().sort_values(ascending=False).index).head(6)
        st.markdown("**Strongest pairs**")
        st.dataframe(pairs.round(2), width="stretch", hide_index=True)
        st.markdown(
            f"""
**Interpretation:**
- `Addicted_Score` and `Conflicts_Over_Social_Media` are almost redundant
  (r = {corr.loc['Addicted_Score', 'Conflicts_Over_Social_Media']:.2f}); usage hours and sleep are also strongly
  (negatively) linked to the addiction score.
- `{TARGET_SOURCE}` (the source of our target) is strongly negatively correlated with the addiction score
  (r = {corr.loc['Addicted_Score', TARGET_SOURCE]:.2f}) and with usage, and positively with sleep
  -> these habits should be good predictors.
- `Age` is only weakly related to everything.

**Decision:** we keep all variables. Random Forest copes well with correlated predictors (it does not
rely on independent features like linear models), although their importance will be *shared* between them.
Redundancy is examined again in Tab 4.
"""
        )

    # ---- 3.3 Encoding ----
    st.subheader("3.3 Encoding of categorical variables (one-hot encoding)")
    sample = df[CATEGORICAL_FEATURES].head(5)
    demo_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(df[CATEGORICAL_FEATURES])
    encoded = pd.DataFrame(
        demo_encoder.transform(sample).astype(int), columns=demo_encoder.get_feature_names_out(), index=sample.index
    )
    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown("**Before** (text categories)")
        st.dataframe(sample, width="stretch")
    with c2:
        st.markdown(f"**After** (0/1 columns - {encoded.shape[1]} columns from {len(CATEGORICAL_FEATURES)} variables)")
        st.dataframe(encoded, width="stretch")
    st.markdown(
        """
**Why:** scikit-learn models only work with numbers. Our categorical variables are **nominal** (no natural order,
e.g. *Instagram* is not "more" than *TikTok*), so one-hot encoding is used instead of simple integer labels,
which would invent a fake order. In the model, the `OneHotEncoder` is fitted on the training set and uses
`handle_unknown='ignore'` so that an unseen category in the test set or the user input does not crash the app.
"""
    )

    # ---- 3.4 Discretization ----
    st.subheader("3.4 Discretization (binning) of daily usage and sleep hours")
    binned = df[["Avg_Daily_Usage_Hours", "Sleep_Hours_Per_Night"]].copy()
    binned["Usage_Group"] = pd.cut(binned["Avg_Daily_Usage_Hours"], USAGE_BINS, labels=USAGE_LABELS, right=False)
    binned["Sleep_Group"] = pd.cut(binned["Sleep_Hours_Per_Night"], SLEEP_BINS, labels=SLEEP_LABELS, right=False)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown("**Before → after** (first rows)")
        st.dataframe(binned.head(8), width="stretch")
    with c2:
        share = pd.crosstab(binned["Usage_Group"], df[TARGET], normalize="index").reindex(columns=CLASS_ORDER)
        fig, ax = plt.subplots(figsize=(6.5, 3.3))
        share.plot(kind="barh", stacked=True, color=[PALETTE[c] for c in CLASS_ORDER], ax=ax)
        ax.set_title("Share of each mental health level per usage group")
        ax.set_xlabel("Share of students")
        ax.set_ylabel("Usage group")
        ax.legend(title="Level", bbox_to_anchor=(1.01, 1), loc="upper left")
        show_fig(fig)
    st.markdown(
        """
**Why:** the bins turn hours into easy-to-read groups and show a clear trend: the heavier the usage, the larger the
share of *Low* mental health. The bin edges are **fixed and domain-based** (e.g. 7-8 h sleep is the commonly
recommended range for young adults), not computed from the data, so they cause no leakage. The binned versions are
used for the **chi-squared test in Tab 4** (which needs categories); the Random Forest itself uses the original
hours, because trees find their own split points and binning would only lose information.
"""
    )

    # ---- 3.5 Outliers ----
    st.subheader("3.5 Outlier check (IQR rule)")
    q1, q3 = df[NUMERIC_FEATURES].quantile(0.25), df[NUMERIC_FEATURES].quantile(0.75)
    iqr = q3 - q1
    low_t, high_t = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = ((df[NUMERIC_FEATURES] < low_t) | (df[NUMERIC_FEATURES] > high_t)).sum()
    out_tbl = pd.DataFrame({"Lower limit": low_t, "Upper limit": high_t, "Outliers (count)": outliers}).round(2)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.dataframe(out_tbl, width="stretch")
    with c2:
        st.markdown(
            f"""
Only **{int(outliers.sum())}** values in total fall outside the 1.5 × IQR limits, and all of them are realistic
(e.g. a student sleeping a little longer or using social media a bit more than the rest).

**Decision:** no outliers are removed or capped. They are genuine answers, and Random Forest is robust to
extreme values because it splits on thresholds rather than computing distances or means.
"""
        )

    # ---- 3.6 Scale check ----
    st.subheader("3.6 Scale check & normalization decision")
    c1, c2 = st.columns([3, 2])
    with c1:
        ranges = df[NUMERIC_FEATURES].agg(["min", "max", "mean", "std"]).T
        ranges["range"] = ranges["max"] - ranges["min"]
        st.markdown("**Value ranges (before scaling)**")
        st.dataframe(ranges.round(2), width="stretch")
        mm = (df[NUMERIC_FEATURES] - df[NUMERIC_FEATURES].min()) / (df[NUMERIC_FEATURES].max() - df[NUMERIC_FEATURES].min())
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
        sns.boxplot(data=df[NUMERIC_FEATURES], orient="h", ax=axes[0])
        axes[0].set_title("Before: original scales")
        axes[0].set_xlabel("Value")
        sns.boxplot(data=mm, orient="h", ax=axes[1])
        axes[1].set_title("After: min-max scaled to [0, 1] (demo)")
        axes[1].set_xlabel("Scaled value")
        axes[1].set_yticklabels([])
        plt.tight_layout()
        show_fig(fig)
    with c2:
        st.markdown(
            f"""
**Observation:** the numeric variables live on different scales - `Age` ranges over
{ranges.loc['Age', 'range']:.0f} years around ~21, `Conflicts_Over_Social_Media` from 0 to 5, sleep from
{ranges.loc['Sleep_Hours_Per_Night', 'min']:.1f} to {ranges.loc['Sleep_Hours_Per_Night', 'max']:.1f} h.
The min-max demo on the right shows how scaling would put them all into [0, 1].

**Decision: no normalization for our model.** We use a **Random Forest** (Tab 5). Each tree splits one
feature at a time on a threshold ("sleep < 6.5 h?"), so multiplying or shifting a feature does not change the
splits or the predictions. Scaling *would* be necessary for **kNN**, which is distance-based: there a variable
with a large range would dominate the distance. The min-max table above is therefore only a demonstration and
is **not** applied to the modelling data.
"""
        )

# ======================================================================================
# TAB 4 - FEATURE IMPORTANCE & SELECTION
# ======================================================================================
with tab4:
    st.header("4. Feature Importance & Selection")
    st.info(
        f"All techniques below are computed on the **training set only** ({len(X_train)} students). "
        "The test set stays untouched for the final evaluation."
    )
    st.markdown(
        """
Our predictors are **mixed** (numeric + categorical), so we combine three techniques that fit these data types:
1. **Correlation coefficient analysis** - for the *numeric* predictors (Spearman, because the target is ordinal: Low < Medium < High).
2. **Chi-squared test** - works for *all* predictors once they are categorical (continuous hours are binned with the fixed bins from Tab 3.4).
3. **Random Forest feature importance** - the importance the actual model assigns to each variable (handles both types).
"""
    )
    y_train_ord = y_train.map({c: i for i, c in enumerate(CLASS_ORDER)})

    # ---- 4.1 Correlation ----
    st.subheader("4.1 Correlation of each numeric predictor with the target")
    rows = []
    for f in NUMERIC_FEATURES:
        rho, p = spearmanr(X_train[f], y_train_ord)
        rows.append({"Feature": f, "Spearman rho": rho, "|rho|": abs(rho), "p-value": p})
    corr_tbl = pd.DataFrame(rows).sort_values("|rho|", ascending=False).reset_index(drop=True)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.dataframe(corr_tbl.style.format({"Spearman rho": "{:.3f}", "|rho|": "{:.3f}", "p-value": "{:.2e}"}),
                     width="stretch", hide_index=True)
    with c2:
        fig, ax = plt.subplots(figsize=(6.5, 3))
        colors = ["#2ca02c" if v > 0 else "#d62728" for v in corr_tbl["Spearman rho"]]
        ax.barh(corr_tbl["Feature"][::-1], corr_tbl["Spearman rho"][::-1], color=colors[::-1])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title("Spearman correlation with mental health level (training set)")
        ax.set_xlabel("Spearman rho (negative = associated with worse mental health)")
        show_fig(fig)
    st.markdown(
        "Negative values mean *the higher the variable, the lower the mental health level*. Addiction score, "
        "conflicts and usage hours are strongly negative, sleep is strongly positive, and age is almost unrelated. "
        "As seen in the heatmap (Tab 3.2), the top numeric predictors are also strongly correlated **with each other**, "
        "so they partly tell the same story."
    )

    # ---- 4.2 Chi-squared ----
    st.subheader("4.2 Chi-squared test of independence (all predictors)")
    chi_X = chi_square_input(X_train)
    rows = []
    for f in FEATURES:
        table = pd.crosstab(chi_X[f], y_train)
        chi2, p, dof, _ = chi2_contingency(table)
        n = table.values.sum()
        cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
        rows.append({"Feature": f, "Chi2": chi2, "dof": dof, "p-value": p, "Cramér's V": cramers_v})
    chi_tbl = pd.DataFrame(rows).sort_values("Cramér's V", ascending=False).reset_index(drop=True)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.dataframe(chi_tbl.style.format({"Chi2": "{:.1f}", "p-value": "{:.2e}", "Cramér's V": "{:.3f}"}),
                     width="stretch", hide_index=True)
    with c2:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        ax.barh(chi_tbl["Feature"][::-1], chi_tbl["Cramér's V"][::-1], color="#1f77b4")
        ax.set_title("Strength of association with the target (training set)")
        ax.set_xlabel("Cramér's V (0 = none, 1 = perfect)")
        show_fig(fig)
    st.markdown(
        "The chi-squared statistic tests whether a predictor and the target are independent; a p-value below 0.05 "
        "means they are related. Because variables have different numbers of categories, we rank them by "
        "**Cramér's V**, a chi-squared-based effect size between 0 and 1 that is comparable across variables."
    )

    # ---- 4.3 Random Forest importance ----
    st.subheader("4.3 Random Forest feature importance")
    rf_imp = original_feature_importance(model, FEATURES)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.dataframe(rf_imp.style.format({"Importance": "{:.3f}"}), width="stretch", hide_index=True)
    with c2:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        ax.barh(rf_imp["Feature"][::-1], rf_imp["Importance"][::-1], color="#9467bd")
        ax.set_title("Random Forest importance (mean decrease in impurity)")
        ax.set_xlabel("Importance (sums to 1)")
        show_fig(fig)
    st.caption(
        "Taken from `feature_importances_` of the trained model (random_state=42, fitted on the training set). "
        "Importances of the one-hot columns are summed back to their original variable."
    )

    # ---- 4.4 Comparison & interpretation ----
    st.subheader("4.4 Comparing the rankings & interpretation")
    comp = pd.DataFrame({"Feature": FEATURES})
    comp["Rank: Random Forest"] = comp["Feature"].map({f: i + 1 for i, f in enumerate(rf_imp["Feature"])})
    comp["Rank: Chi-squared (Cramér's V)"] = comp["Feature"].map({f: i + 1 for i, f in enumerate(chi_tbl["Feature"])})
    comp["Rank: |Spearman| (numeric only)"] = comp["Feature"].map({f: i + 1 for i, f in enumerate(corr_tbl["Feature"])})
    comp = comp.sort_values("Rank: Random Forest").reset_index(drop=True)
    st.dataframe(comp, width="stretch", hide_index=True)
    top3 = ", ".join(f"`{f}`" for f in rf_imp["Feature"].head(3))
    bottom3 = ", ".join(f"`{f}`" for f in rf_imp["Feature"].tail(3))
    st.markdown(
        f"""
**Most important (Random Forest):** {top3}. **Least important:** {bottom3}.

- **Does it make sense?** Yes. The strongest predictors are the *behavioural* ones: how addicted students feel,
  how much they use social media, how much they sleep and whether it already causes conflicts or hurts their
  studies. This matches the charts in Tab 2: clearly shifted histograms/box plots for usage and sleep, and a large
  gap between the classes for the addiction score.
- **Demographics matter little:** `Gender`, `Age`, `Academic_Level` and `Relationship_Status` are at the bottom in
  every method (Gender is not even significant in the chi-squared test, p > 0.05) - wellbeing
  in this data depends on *habits* rather than on who the student is, which is good news for interventions.
- **Agreement between methods:** the three techniques broadly agree on the top and bottom groups. Differences come
  from what each method measures: Spearman only sees monotonic numeric relationships; chi-squared rewards
  categorical variables with "pure" categories (e.g. `Affects_Academic_Performance`: every student answering *No* is
  in the *High* class; several small platforms contain only one class); Random Forest *shares* importance between
  correlated variables such as `Addicted_Score` and `Conflicts_Over_Social_Media`, so each looks smaller than alone.
"""
    )

    # ---- 4.5 Feature selection ----
    st.subheader("4.5 Feature selection: does a smaller model work as well?")
    st.markdown(
        "We train the same Random Forest with only the **top-k** variables of the Random Forest ranking. To choose *k* "
        "without peeking at the test set we use **5-fold cross-validation on the training set**; the test accuracy is "
        "shown only for comparison."
    )

    @st.cache_data
    def topk_curve(ranking: tuple, n_estimators: int, max_depth):
        Xtr, Xte, ytr, yte = get_split()
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        res = []
        for k in range(1, len(ranking) + 1):
            feats = list(ranking[:k])
            pipe = build_pipeline([f for f in feats if f in NUMERIC_FEATURES],
                                  [f for f in feats if f in CATEGORICAL_FEATURES], n_estimators, max_depth)
            cv_acc = cross_val_score(pipe, Xtr[feats], ytr, cv=cv, scoring="accuracy").mean()
            pipe.fit(Xtr[feats], ytr)
            res.append({"k": k, "Added feature": feats[-1], "CV accuracy (train)": cv_acc,
                        "Test accuracy": accuracy_score(yte, pipe.predict(Xte[feats]))})
        return pd.DataFrame(res)

    curve = topk_curve(tuple(rf_imp["Feature"]), n_estimators, max_depth)
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.plot(curve["k"], curve["CV accuracy (train)"], marker="o", label="5-fold CV accuracy (training set)")
        ax.plot(curve["k"], curve["Test accuracy"], marker="s", linestyle="--", label="Test accuracy")
        ax.set_xticks(curve["k"])
        ax.set_xlabel("Number of top features used (k)")
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy vs. number of selected features")
        ax.legend()
        show_fig(fig)
    with c2:
        k = st.slider("Choose k (top-k features)", 1, len(FEATURES), 5)
        row = curve.loc[curve["k"] == k].iloc[0]
        full = curve.iloc[-1]
        st.markdown(f"**Top-{k} features:** " + ", ".join(f"`{f}`" for f in rf_imp["Feature"].head(k)))
        m1, m2 = st.columns(2)
        m1.metric(f"Test accuracy (top-{k})", f"{row['Test accuracy']:.2%}",
                  f"{row['Test accuracy'] - full['Test accuracy']:+.2%} vs. all 10")
        m2.metric(f"CV accuracy (top-{k})", f"{row['CV accuracy (train)']:.2%}",
                  f"{row['CV accuracy (train)'] - full['CV accuracy (train)']:+.2%} vs. all 10")
        best_k = int(curve.loc[curve["CV accuracy (train)"].idxmax(), "k"])
        best_cv = curve["CV accuracy (train)"].max()
        st.caption(
            f"Best cross-validated k on the training set: **{best_k}** (CV accuracy {best_cv:.2%}; "
            f"all 10 features: {full['CV accuracy (train)']:.2%})."
        )
    st.markdown(
        f"""
**Reading the curve:** the first variable (`{rf_imp['Feature'].iloc[0]}`) alone already classifies most students
correctly (CV accuracy {curve['CV accuracy (train)'].iloc[0]:.1%}), which confirms it is the dominant predictor. Adding the
next habit variables raises the accuracy further, while the last, demographic variables change it only marginally.

**Decision:** the best cross-validated subset (k = {best_k}) is practically as good as the full set, so dropping
variables brings no real gain. The final model in Tab 5 therefore keeps **all 10 predictors**: Random Forest is
not harmed by weak features, and the prediction form stays complete. Note that the test accuracy is only shown for
comparison - *k* was judged on the training-set cross-validation, never on the test set.
"""
    )

# ======================================================================================
# TAB 5 - CLASSIFICATION MODEL
# ======================================================================================
with tab5:
    st.header("5. Classification Model - Random Forest")
    main, side = st.columns([3, 1])
    with side:
        st.markdown("### 📊 Model performance")
        st.metric("Test accuracy", f"{accuracy:.2%}")
        st.metric("Test error rate (1 - accuracy)", f"{error_rate:.2%}")
        st.metric("Training accuracy", f"{train_accuracy:.2%}")
        st.caption(f"Test set: {len(X_test)} students never seen during training.")
    with main:
        st.subheader("5.1 Train / test split")
        split_tbl = pd.DataFrame(
            {"Training set": y_train.value_counts().reindex(CLASS_ORDER),
             "Test set": y_test.value_counts().reindex(CLASS_ORDER)}
        )
        split_tbl.loc["Total"] = split_tbl.sum()
        c1, c2 = st.columns([2, 3])
        c1.dataframe(split_tbl, width="stretch")
        c2.markdown(
            f"""
- **80% training / 20% test** (`test_size=0.2`, `random_state=42`) → {len(X_train)} / {len(X_test)} students.
- `stratify=y` keeps the class proportions identical in both sets.
- The split happens **before** any pre-processing is fitted.
"""
        )

        st.subheader("5.2 Why Random Forest?")
        st.markdown(
            """
- **Mixed data:** 5 numeric + 5 categorical predictors - trees handle one-hot columns and numbers naturally.
- **No scaling needed** (see the scale check in Tab 3.6) - kNN would need standardization and suffers from the
  many 0/1 one-hot columns in distance calculations.
- **Non-linear relationships & interactions** (e.g. short sleep *and* high usage) are captured automatically.
- **Robust** to outliers and correlated predictors, and averaging many trees reduces overfitting.
- **Interpretable** through feature importances (Tab 4) and gives **class probabilities** for Tab 6.
"""
        )

        st.subheader("5.3 Leakage-free pipeline")
        st.markdown(
            "All pre-processing lives inside one scikit-learn `Pipeline`. Calling `fit` on the training set makes the "
            "imputers and the encoder learn **only from training data**; the test set and the user input in Tab 6 "
            "are transformed with exactly the same fitted steps by `model.predict()`. Normalization is deliberately "
            "**not** included (decision in Tab 3.6)."
        )
        st.code(
            f"""X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

preprocess = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_FEATURES),
])
model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", RandomForestClassifier(n_estimators={n_estimators}, max_depth={max_depth}, random_state=42)),
])
model.fit(X_train, y_train)          # everything learns from the training set only
y_pred = model.predict(X_test)       # test set processed with training statistics
accuracy = accuracy_score(y_test, y_pred);  error_rate = 1 - accuracy""",
            language="python",
        )

        st.subheader("5.4 Results on the test set")
        c1, c2 = st.columns(2)
        with c1:
            cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
            fig, ax = plt.subplots(figsize=(4.8, 3.9))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER,
                        cbar=False, ax=ax)
            ax.set_title("Confusion matrix (test set)")
            ax.set_xlabel("Predicted level")
            ax.set_ylabel("True level")
            show_fig(fig)
        with c2:
            rep = pd.DataFrame(classification_report(y_test, y_pred, labels=CLASS_ORDER, output_dict=True)).T
            st.markdown("**Classification report**")
            st.dataframe(rep.round(3), width="stretch")

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

        @st.cache_data
        def cv_scores(n_estimators: int, max_depth):
            Xtr, _, ytr, _ = get_split()
            return cross_val_score(build_pipeline(NUMERIC_FEATURES, CATEGORICAL_FEATURES, n_estimators, max_depth),
                                   Xtr, ytr, cv=cv, scoring="accuracy")

        scores = cv_scores(n_estimators, max_depth)
        big_jumps = int(cm[0, 2] + cm[2, 0])
        jump_text = (
            "Most mistakes happen between neighbouring classes (Low ↔ Medium, Medium ↔ High) - no *Low* student is "
            "predicted as *High* or vice versa - which makes sense because *Medium* is a single score value sitting "
            "between the other two."
            if big_jumps == 0
            else f"Most mistakes happen between neighbouring classes; only {big_jumps} test student(s) were confused "
                 "between the extreme classes Low and High."
        )
        st.markdown(
            f"""
**Interpretation:** the model classifies **{accuracy:.1%}** of the unseen test students correctly
(error rate **{error_rate:.1%}**). As a sanity check, 5-fold cross-validation on the training set gives
**{scores.mean():.1%} ± {scores.std():.1%}**, close to the test accuracy, so the result is not a lucky split.
{jump_text} The training accuracy of {train_accuracy:.1%} is higher than the test accuracy, as usual for fully grown
trees; you can limit `max_depth` in the sidebar to see how this gap changes.

**Honest note:** the accuracy is high because in this survey the habit variables (addiction score, usage, sleep,
academic impact) are very strongly tied to the self-rated mental health score, as the heatmap in Tab 3 already
showed. It is *not* caused by leakage: `{TARGET_SOURCE}` is excluded and every fitted step sees only training data.
Real-world data would probably be noisier, so the accuracy should be seen as an upper bound.
"""
        )

# ======================================================================================
# TAB 6 - MAKE A PREDICTION
# ======================================================================================
with tab6:
    st.header("6. Make a Prediction")
    st.markdown(
        "Enter a student's habits below and click **Predict**. The input goes through **the same fitted pipeline** "
        "(imputer + one-hot encoder learned on the training set) as the training data, then the Random Forest predicts."
    )
    form_col, result_col = st.columns([3, 2])
    options = {c: sorted(X_train[c].unique().tolist()) for c in CATEGORICAL_FEATURES}
    with form_col:
        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                age = st.slider("Age", 16, 30, int(X_train["Age"].median()))
                gender = st.selectbox("Gender", options["Gender"])
                level = st.selectbox("Academic level", options["Academic_Level"],
                                     index=options["Academic_Level"].index("Undergraduate"))
                relationship = st.selectbox("Relationship status", options["Relationship_Status"],
                                            index=options["Relationship_Status"].index("Single"))
                platform = st.selectbox("Most used platform", options["Most_Used_Platform"],
                                        index=options["Most_Used_Platform"].index("Instagram"))
            with c2:
                usage = st.slider("Average daily social media usage (hours)", 0.0, 12.0,
                                  float(round(X_train["Avg_Daily_Usage_Hours"].median(), 1)), step=0.1)
                sleep = st.slider("Sleep per night (hours)", 3.0, 11.0,
                                  float(round(X_train["Sleep_Hours_Per_Night"].median(), 1)), step=0.1)
                addicted = st.slider("Self-rated addiction score (1 = not at all, 10 = extremely)", 1, 10,
                                     int(X_train["Addicted_Score"].median()))
                conflicts = st.slider("Conflicts over social media (0-5)", 0, 5,
                                      int(X_train["Conflicts_Over_Social_Media"].median()))
                affects = st.radio("Does social media affect your academic performance?",
                                   options["Affects_Academic_Performance"], horizontal=True)
            submitted = st.form_submit_button("🔮 Predict mental health level", type="primary",
                                              width="stretch")

    with result_col:
        st.markdown("### Model reliability")
        m1, m2 = st.columns(2)
        m1.metric("Test accuracy", f"{accuracy:.2%}")
        m2.metric("Error rate", f"{error_rate:.2%}")
        if submitted:
            user_input = pd.DataFrame(
                [{
                    "Age": age, "Avg_Daily_Usage_Hours": usage, "Sleep_Hours_Per_Night": sleep,
                    "Conflicts_Over_Social_Media": conflicts, "Addicted_Score": addicted, "Gender": gender,
                    "Academic_Level": level, "Most_Used_Platform": platform,
                    "Relationship_Status": relationship, "Affects_Academic_Performance": affects,
                }]
            )[FEATURES]
            pred = model.predict(user_input)[0]
            proba = pd.Series(model.predict_proba(user_input)[0], index=model.classes_).reindex(CLASS_ORDER)
            messages = {
                "Low": ("error", "🔴 **Predicted mental health level: LOW**\n\nThese habits are typical of students "
                                 "with poor self-rated mental health. Consider less screen time, more sleep and talking "
                                 "to a counsellor."),
                "Medium": ("warning", "🟠 **Predicted mental health level: MEDIUM**\n\nSome habits (e.g. usage or sleep) "
                                      "may be worth improving."),
                "High": ("success", "🟢 **Predicted mental health level: HIGH**\n\nThese habits are typical of students "
                                    "with good self-rated mental health."),
            }
            kind, text = messages[pred]
            getattr(st, kind)(text)
            fig, ax = plt.subplots(figsize=(5, 2.6))
            bars = ax.barh(proba.index, proba.values, color=[PALETTE[c] for c in proba.index])
            ax.bar_label(bars, labels=[f"{v:.0%}" for v in proba.values], padding=3)
            ax.set_xlim(0, 1.12)
            ax.set_title("Predicted class probabilities")
            ax.set_xlabel("Probability (share of trees voting)")
            show_fig(fig)
            with st.expander("Show the input row sent to the model"):
                st.dataframe(user_input, width="stretch", hide_index=True)
        else:
            st.info("Fill in the form and click **Predict** to see the result here.")
        st.caption("⚠️ Educational demo trained on a survey dataset - not a medical or psychological diagnosis.")

st.divider()
st.caption(
    "Programming for Data Science - Term Project · Data: Students' Social Media Addiction (Adil Shamim, Kaggle) · "
    "Built with Streamlit, pandas, seaborn and scikit-learn."
)
