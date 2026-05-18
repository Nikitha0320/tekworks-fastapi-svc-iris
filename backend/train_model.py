import pandas as pd
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Step 1: Load Iris dataset
iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["target"] = iris.target

print("Dataset Preview:")
print(df.head())

# Step 2: Select features and target
X = df.drop("target", axis=1)
y = df["target"]

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Step 4: Train SVC model
model = SVC(kernel="rbf", C=1.0, gamma="scale")

model.fit(X_train, y_train)

# Step 5: Predictions
y_pred = model.predict(X_test)

# Step 6: Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# Step 7: Save model
joblib.dump(model, "svc_iris_model.pkl")

print("✅ SVC model saved as svc_iris_model.pkl")