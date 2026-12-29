
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load dataset
data = pd.read_excel("dataset/iris.csv.xlsx")
print("Dataset loaded successfully")

# 2. Separate X and y
X = data.drop("target", axis=1)
y = data["target"]

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Scale data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Create folder
os.makedirs("model_versions", exist_ok=True)

# 6. Train three models
results = []

for i, c in enumerate([0.1, 1, 10]):

    model = LogisticRegression(C=c, max_iter=500)
    model.fit(X_train, y_train)

    # Check accuracy
    prediction = model.predict(X_test)
    accuracy = accuracy_score(y_test, prediction)

    # Save model
    joblib.dump(model, f"model_versions/model_v{i+1}.pkl")

    # Store accuracy
    results.append([f"Model V{i+1}", accuracy])

    print(f"Model V{i+1} Accuracy:", round(accuracy * 100, 2), "%")

# 7. Save scaler
joblib.dump(scaler, "model_versions/scaler.pkl")

# 8. Save accuracy comparison
comparison = pd.DataFrame(results, columns=["Model", "Accuracy"])
comparison.to_csv("model_versions/accuracy_comparison.csv", index=False)

print("\nAccuracy Comparison:")
print(comparison)

print("\nAll models and accuracy saved successfully!")
