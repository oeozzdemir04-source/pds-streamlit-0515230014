# 📱 Digital Wellbeing: Predicting Students' Mental Health Level from Social Media & Sleep Habits

**Programming for Data Science - Term Project: Build & Deploy a Classification App with Streamlit**

| | |
|---|---|
| **Student** | `<NAME SURNAME>` |
| **Student number** | `<STUDENT NUMBER>` |
| **Live app** | `<https://YOUR-APP-NAME.streamlit.app>` |
| **Repository** | `<https://github.com/USERNAME/REPOSITORY>` |

---

## 1. Project summary

Students spend several hours a day on social media, and heavy use, short sleep and constant scrolling are
increasingly linked to stress, anxiety and weaker academic results. **This app classifies a student's
mental health level as _Low_, _Medium_ or _High_ based on their daily social media use, sleep and related
habits.**

**Who benefits?**
- **Universities and schools:** early, anonymous screening to point students to counselling or digital-detox programmes.
- **Digital health app developers:** a lightweight model that can trigger wellbeing tips inside an app.
- **Students and other users:** self-awareness about how screen time and sleep relate to wellbeing.

> ⚠️ This is an educational project, not a medical or psychological diagnosis tool.

## 2. Dataset

- **Name:** Students' Social Media Addiction
- **Creator / owner:** Adil Shamim (Kaggle), 2025
- **Source:** https://www.kaggle.com/datasets/adilshamim8/social-media-addiction-vs-relationships
- **File in this repo:** [`data/students_social_media_addiction.csv`](data/students_social_media_addiction.csv)
- **Size:** 705 rows × 13 columns, no missing values
- **One row = one student** (an anonymised survey respondent aged 18-24, from many countries). The data has no names or other personal identifiers.
- **License:** as stated on the Kaggle dataset page (it is shared there for research and educational use). Credit goes to the dataset creator.

**Target variable: `Mental_Health_Level`** (Low / Medium / High). It comes from the self-rated
`Mental_Health_Score` (1 = very poor, 10 = excellent), grouped with fixed cut-offs:
Low = 1-5, Medium = 6, High = 7-10. The class sizes are 202 / 219 / 284 students. `Mental_Health_Score` itself
is **not** used as a predictor.

**Predictive variables (10):**

| Variable | Type | Description |
|---|---|---|
| Age | numeric | Age in years |
| Avg_Daily_Usage_Hours | numeric | Average daily social media use (hours) |
| Sleep_Hours_Per_Night | numeric | Average sleep per night (hours) |
| Conflicts_Over_Social_Media | numeric | Conflicts caused by social media (0-5) |
| Addicted_Score | numeric | Self-rated addiction score (1-10) |
| Gender | categorical | Male / Female |
| Academic_Level | categorical | High School / Undergraduate / Graduate |
| Most_Used_Platform | categorical | Instagram, TikTok, Facebook, … (12 platforms) |
| Relationship_Status | categorical | Single / In Relationship / Complicated |
| Affects_Academic_Performance | categorical | Yes / No |

**Columns that are not used:** `Student_ID` (an identifier), `Country` (110 values, many with only 1-3 students, so it would cause overfitting) and
`Mental_Health_Score` (the target comes from it, so using it would be leakage).

## 3. What the app contains

| Tab | Content |
|---|---|
| 1. Data Overview | Problem and relevance, dataset source, preview, shape, data types, `describe()`, target and predictors, class distribution |
| 2. Data Visualization | Histogram, box plot, scatter plot and a platform bar chart, each with an explanation, plus an interactive explorer |
| 3. Data Pre-processing | Missing values and duplicates, correlation heatmap, one-hot encoding (before/after), discretization (binning), IQR outlier check, scale check and normalization decision |
| 4. Feature Importance & Selection | Spearman correlation, chi-squared test (Cramér's V) and Random Forest importance, all computed on the training set; comparison of the rankings; top-k feature selection with cross-validation |
| 5. Classification Model | Stratified 80/20 split, leakage-free `Pipeline` (imputer + one-hot encoder + Random Forest), reason for choosing the model, accuracy and error rate, confusion matrix, classification report, cross-validation check |
| 6. Make a Prediction | Input form → the same fitted pipeline → predicted class with class probabilities, with accuracy and error rate shown next to it |

**Leakage prevention:** every step that learns from the data (imputers, one-hot encoder, feature importance and selection)
is fitted on the **training set only**. The final model is a single scikit-learn `Pipeline`, so the test set and the user's input
are processed with exactly the same fitted steps. The model does not need normalization because Random Forest does not depend on feature scale (this decision is explained in Tab 3).

## 4. How to run the app locally

```bash
git clone <https://github.com/USERNAME/REPOSITORY>.git
cd <REPOSITORY>
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## 5. Repository structure

```
├── app.py                                   # Streamlit application
├── requirements.txt                         # Python dependencies
├── data/students_social_media_addiction.csv # Dataset
└── README.md
```

## 6. References

1. Shamim, A. (2025). *Students' Social Media Addiction* [Dataset]. Kaggle. https://www.kaggle.com/datasets/adilshamim8/social-media-addiction-vs-relationships
2. Streamlit documentation: https://docs.streamlit.io (`st.tabs`, `st.sidebar`, `st.columns`, `st.form`, `st.cache_data`, `st.cache_resource`)
3. scikit-learn documentation: https://scikit-learn.org/stable/ (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `RandomForestClassifier`, `train_test_split`, `cross_val_score`)
4. SciPy documentation: `scipy.stats.chi2_contingency`, `scipy.stats.spearmanr`. https://docs.scipy.org/doc/scipy/reference/stats.html
5. pandas (https://pandas.pydata.org/docs/), Matplotlib (https://matplotlib.org/stable/) and seaborn (https://seaborn.pydata.org/) documentation
6. Cramér's V (an effect size based on chi-squared): https://en.wikipedia.org/wiki/Cram%C3%A9r%27s_V
7. Course material: Programming for Data Science, lecture notes and term project description (data leakage note and pipeline example).

## 7. AI Use Statement

> **Fill this in honestly with your own words before submitting.** Below is a draft that describes how AI was used in this project.

- **Tool:** Google Antigravity (AI coding assistant, Claude model).
- **What it was used for:** setting up the project structure, finding a public copy of the dataset, drafting the Streamlit code for the six tabs (charts, pre-processing demos, feature importance, the pipeline and the prediction form), and drafting this README.
- **How I checked the output:** I ran the app locally (`streamlit run app.py`) and went through every tab. I checked that the train/test split happens before any fitting and that all fitted steps are inside the `Pipeline` (no data leakage). I compared the explanations next to the charts with the numbers in the charts and tables, and I tried the prediction form with different inputs. I went through the code line by line to make sure I understand it and can explain every step.
- **Results:** the reported accuracy and error rate are the real values computed by the app on the test set. They were not changed by hand.
