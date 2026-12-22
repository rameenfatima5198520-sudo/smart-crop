"""Smart Crop Recommendation System.

Run in the terminal:  streamlit run smart_crop.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import streamlit as st

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
NAMES = ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)", "Temperature (°C)",
         "Humidity (%)", "Soil pH", "Rainfall (mm)"]
LABELS = dict(zip(FEATURES, NAMES))

st.set_page_config(page_title="Smart Crop Recommendation", page_icon="🌾", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(Path(__file__).with_name("Crop_recommendation.csv"))


@st.cache_resource(show_spinner="Training the models. This happens once...")
def train_model():
    data = load_data()
    data = data.dropna().drop_duplicates()

    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data["label"], test_size=0.2, stratify=data["label"], random_state=42)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "Naive Bayes": GaussianNB(),
        "SVM": make_pipeline(StandardScaler(), SVC()),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    }
    scores = {name: cross_val_score(m, X_train, y_train, cv=5).mean() for name, m in models.items()}

    best = max(scores, key=scores.get)  # on a tie, the first model listed wins
    model = models[best].fit(X_train, y_train)
    predicted = model.predict(X_test)
    labels = sorted(data["label"].unique())

    return {
        "model": model,
        "name": best,
        "cv": scores,
        "accuracy": accuracy_score(y_test, predicted),
        "report": classification_report(y_test, predicted, output_dict=True),
        "labels": labels,
        "matrix": confusion_matrix(y_test, predicted, labels=labels),
    }


if not Path(__file__).with_name("Crop_recommendation.csv").exists():
    st.error("Put Crop_recommendation.csv in the same folder as this file.")
    st.stop()
data, saved = load_data(), train_model()


def home():
    st.title("Smart Crop Recommendation System")
    st.write("Find the crop that suits your soil and weather, using supervised machine learning.")
    a, b, c, d = st.columns(4)
    a.metric("Records", f"{len(data):,}")
    b.metric("Crops", data["label"].nunique())
    c.metric("Input features", len(FEATURES))
    d.metric("Test accuracy", f"{saved['accuracy']:.2%}")
    st.subheader("How it works")
    st.markdown("1. Measure your soil and local weather.\n2. Enter the seven values.\n"
                "3. Review the recommended crop and other options.")
    st.subheader("Selected model")
    st.write(saved["name"])
    st.subheader("Average conditions for each crop")
    st.dataframe(data.groupby("label")[FEATURES].mean().round(2).rename(columns=LABELS))


def predict():
    st.title("Crop prediction")
    with st.form("inputs"):
        columns = st.columns(2)
        values = {}
        for i, f in enumerate(FEATURES):
            values[f] = columns[i % 2].number_input(
                LABELS[f], float(data[f].min()), float(data[f].max()), float(data[f].median()))
        submitted = st.form_submit_button("Recommend a crop")
    if submitted:
        row = pd.DataFrame([values])
        model = saved["model"]
        probabilities = pd.Series(model.predict_proba(row)[0], index=model.classes_)
        st.success(f"Recommended crop: {model.predict(row)[0].title()}")
        st.subheader("Top three by model probability")
        st.bar_chart(probabilities.nlargest(3))
        st.subheader("Values used")
        st.dataframe(row.rename(columns=LABELS), hide_index=True)
    st.caption("Educational prototype. Confirm with a soil test and an agricultural expert.")


def analytics():
    st.title("Data analytics")
    st.subheader("Records per crop")
    st.bar_chart(data["label"].value_counts())
    feature = st.selectbox("Feature", FEATURES, format_func=LABELS.get)
    fig, ax = plt.subplots(figsize=(11, 4))
    sns.boxplot(data=data, x="label", y=feature, ax=ax, color="#6fca93")
    ax.set(xlabel="Crop", ylabel=LABELS[feature])
    ax.tick_params(axis="x", rotation=90)
    st.pyplot(fig)
    st.subheader("Correlation between features")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(data[FEATURES].corr(), annot=True, fmt=".2f", cmap="BrBG", center=0, ax=ax)
    st.pyplot(fig)


def performance():
    st.title("Model performance")
    report = saved["report"]
    for column, key in zip(st.columns(3), ["precision", "recall", "f1-score"]):
        column.metric(f"Average {key}", f"{report['macro avg'][key]:.2%}")
    st.subheader("Cross-validation accuracy")
    st.bar_chart(pd.Series(saved["cv"]))
    st.subheader("Results for each crop")
    st.dataframe(pd.DataFrame({c: report[c] for c in saved["labels"]}).T)
    st.subheader("Confusion matrix")
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(saved["matrix"], annot=True, fmt="d", cmap="Greens",
                xticklabels=saved["labels"], yticklabels=saved["labels"], ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual")
    st.pyplot(fig)
    if hasattr(saved["model"], "feature_importances_"):
        st.subheader("Feature importance")
        st.bar_chart(pd.Series(saved["model"].feature_importances_, index=NAMES))


def about():
    st.title("About the project")
    st.write("CS2141 Artificial Intelligence Lab, BS Artificial Intelligence, Faculty of "
             "Computing, Shifa Tameer-e-Millat University, Islamabad.")
    st.write("Group members: Afeera and Rameen. Instructor: Mr. Muhammad Tahir.")
    st.write("Dataset: Crop Recommendation Dataset by Atharva Ingle (Kaggle).")
    st.write("Limitations: covers only the crops in the dataset, may not represent all regions "
             "of Pakistan, and does not replace soil testing or expert advice.")


st.navigation([st.Page(home, title="Home"), st.Page(predict, title="Prediction"),
               st.Page(analytics, title="Analytics"), st.Page(performance, title="Performance"),
               st.Page(about, title="About")]).run()
