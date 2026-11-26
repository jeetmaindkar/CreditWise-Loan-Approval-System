from pathlib import Path
import json, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "dataset" / "loan_approval_data.csv")
df["Loan_Approved"] = df["Loan_Approved"].fillna(df["Loan_Approved"].mode()[0]).astype(str).str.strip()
X = df.drop(columns=["Applicant_ID", "Loan_Approved"])
y = df["Loan_Approved"]
numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = ["Employment_Status", "Marital_Status", "Loan_Purpose", "Property_Area", "Gender", "Employer_Category"]
pre = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="mean"))]), numeric_cols),
    ("education", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), ["Education_Level"]),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore"))]), cat_cols),
])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
models = {"logistic_regression": LogisticRegression(max_iter=1000),
          "knn": KNeighborsClassifier(n_neighbors=5),
          "gaussian_naive_bayes": GaussianNB()}
results = {}
for name, estimator in models.items():
    pipe = Pipeline([("preprocessor", pre), ("scaler", StandardScaler()), ("model", estimator)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results[name] = {"accuracy": round(accuracy_score(y_test, pred), 4),
                     "precision": round(precision_score(y_test, pred, pos_label="Yes", zero_division=0), 4),
                     "recall": round(recall_score(y_test, pred, pos_label="Yes", zero_division=0), 4),
                     "f1": round(f1_score(y_test, pred, pos_label="Yes", zero_division=0), 4)}
    joblib.dump(pipe, ROOT / "models" / f"{name}.joblib")
(ROOT / "models" / "model_metrics.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
