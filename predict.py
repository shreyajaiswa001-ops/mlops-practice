
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("model_versions/model_v1.pkl")
scaler = joblib.load("model_versions/scaler.pkl")

# Take input
sl = float(input("Enter sepal length: "))
sw = float(input("Enter sepal width: "))
pl = float(input("Enter petal length: "))
pw = float(input("Enter petal width: "))

# Create input with column names
data = pd.DataFrame([[sl, sw, pl, pw]],
    columns=["sepal_length", "sepal_width",
             "petal_length", "petal_width"])

# Scale and predict
data = scaler.transform(data)
result = model.predict(data)

print("Predicted Iris class:", result[0])
