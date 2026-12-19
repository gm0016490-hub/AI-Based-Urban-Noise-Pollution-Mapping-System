import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("urban_noise_data_1000.csv")

print(df.head())
print(df.shape)
print(df.info())

X = df.drop(columns=["risk_level", "record_id", "timestamp"])
y = df["risk_level"]

print(X.head())
print(y.head())

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(include="object").columns.tolist()

print("Numerical columns:", num_cols)
print("Categorical columns:", cat_cols)

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])

model = Pipeline([
    ("preprocessor", preprocessor),

    ("classifier", RandomForestClassifier(
        n_estimators=500,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

model.fit(X_train, y_train)

print("Model training completed!")


y_pred = model.predict(X_test)

print(y_pred[:10])

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy * 100, "%")


print(classification_report(y_test, y_pred))


cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("CV Scores:", scores * 100)
print("Average CV Accuracy:", scores.mean() * 100)


joblib.dump(model, "urban_noise_risk_model.pkl")

print("Model saved successfully!")


sample = X_test.iloc[[0]]

prediction = model.predict(sample)

print("Predicted Risk:", prediction[0])

