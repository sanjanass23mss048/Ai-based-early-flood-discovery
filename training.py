import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# =========================
# 1. LOAD DATASET
# =========================
df = pd.read_csv("dataset.csv")

print("Dataset loaded successfully")
print("Columns:", df.columns.tolist())

# =========================
# 2. CREATE FLOOD LEVEL (RULE BASED)
# =========================
def get_flood_level(rainfall):
    if rainfall < 100:
        return "Low"
    elif rainfall < 200:
        return "Moderate"
    else:
        return "High"

df["flood_level"] = df["rainfall_mm"].apply(get_flood_level)

print("\nFlood level distribution:")
print(df["flood_level"].value_counts())

# =========================
# 3. ENCODE CATEGORICAL DATA
# =========================
district_encoder = LabelEncoder()
area_encoder = LabelEncoder()
flood_encoder = LabelEncoder()

df["district"] = district_encoder.fit_transform(df["district"])
df["area"] = area_encoder.fit_transform(df["area"])
df["flood_level"] = flood_encoder.fit_transform(df["flood_level"])

# =========================
# 4. FEATURES & TARGET
# =========================
X = df[
    [
        "district",
        "area",
        "rainfall_mm",
        "temperature_c",
        "humidity_percent",
        "latitude",
        "longitude",
    ]
]

y = df["flood_level"]

# =========================
# 5. TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 6. TRAIN MODEL
# =========================
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# 7. EVALUATION
# =========================
y_pred = model.predict(X_test)

print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# =========================
# 8. SAVE MODEL & ENCODERS
# =========================
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/flood_model.pkl")
joblib.dump(district_encoder, "model/district_encoder.pkl")
joblib.dump(area_encoder, "model/area_encoder.pkl")
joblib.dump(flood_encoder, "model/flood_encoder.pkl")

print("\n✅ Model and encoders saved successfully!")
