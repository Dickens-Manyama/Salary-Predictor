import os

from flask import Flask, render_template, request
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score
import joblib

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "salary_data_tanzania_full.csv")
MODEL_PATH = os.path.join(BASE_DIR, "salary_model_tanzania.pkl")

EDUCATION_LEVELS = [
    "High School",
    "Bachelor",
    "Master",
    "PhD",
]

LOCATIONS = [
    "Dar es Salaam",
    "Arusha",
    "Mwanza",
    "Dodoma",
    "Mbeya",
    "Morogoro",
    "Tanga",
    "Zanzibar",
]

def train_model():
    data = pd.read_csv(CSV_PATH)

    if "YearsExperience" not in data.columns or "Salary" not in data.columns:
        raise ValueError("CSV must include YearsExperience and Salary columns.")

    feature_columns = ["YearsExperience"]
    if "EducationLevel" in data.columns:
        feature_columns.append("EducationLevel")
    if "Region" in data.columns:
        feature_columns.append("Region")

    X = data[feature_columns]
    y = data["Salary"]

    # Split into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    categorical_features = [
        column for column in ["EducationLevel", "Region"] if column in feature_columns
    ]
    numeric_features = ["YearsExperience"]

    if categorical_features:
        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
                ("num", "passthrough", numeric_features),
            ]
        )
        model = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("regressor", LinearRegression()),
            ]
        )
    else:
        model = Pipeline(
            steps=[
                ("regressor", LinearRegression()),
            ]
        )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    print(f"Test R^2: {r2:.4f}")

    joblib.dump({"model": model, "features": feature_columns}, MODEL_PATH)


def load_model():
    try:
        loaded = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        train_model()
        loaded = joblib.load(MODEL_PATH)

    if isinstance(loaded, dict):
        return loaded["model"], loaded["features"]

    return loaded, ["YearsExperience"]


model, model_features = load_model()

@app.route('/', methods=['GET', 'POST'])
def predict_salary():
    predicted_salary = None
    error_message = None
    selected_education = None
    selected_location = None
    if request.method == "POST":
        try:
            # Get the years of experience from the form
            years_experience = float(request.form["years_experience"])
            selected_education = request.form.get("education_level")
            selected_location = request.form.get("location")

            input_payload = {
                "YearsExperience": years_experience,
                "EducationLevel": selected_education,
                "Region": selected_location,
            }
            input_data = pd.DataFrame([{key: input_payload[key] for key in model_features}])
            predicted_salary = model.predict(input_data)[0]
        except ValueError:
            error_message = "Please enter a valid number for years of experience."

    return render_template(
        "index.html",
        predicted_salary=predicted_salary,
        error_message=error_message,
        education_levels=EDUCATION_LEVELS,
        locations=LOCATIONS,
        selected_education=selected_education,
        selected_location=selected_location,
        show_education="EducationLevel" in model_features,
        show_region="Region" in model_features,
    )

if __name__ == '__main__':
    app.run(debug=True)


