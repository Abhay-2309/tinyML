# ml_training/scripts/train_and_save_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import pickle
import seaborn as sns # For visualizing the confusion matrix
import matplotlib.pyplot as plt

# Load processed dataset
data = pd.read_csv("./data/processed_data.csv")

# Define features and target
features = ["soil_ec", "soil_moisture", "temperature", "humidity"]
X = data[features]
y = data["water"]  # Target: 1 = water, 0 = don't water

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y # stratify is good for imbalanced datasets
)

# --- NEW: Scale the features ---
# Create the scaler
scaler = StandardScaler()
# Fit the scaler ONLY on the training data to avoid data leakage
X_train_scaled = scaler.fit_transform(X_train)
# Transform the test data using the same scaler
X_test_scaled = scaler.transform(X_test)


# Random Forest training on SCALED data
model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
model.fit(X_train_scaled, y_train)

# --- IMPROVED: More detailed evaluation ---
y_pred = model.predict(X_test_scaled)

print("✅ Classification Report:")
print(classification_report(y_test, y_pred))

# Optional: Visualize the Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


# --- NEW: Save the scaler along with the model ---
with open("./Models/random_forest_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("🎉 Model saved to random_forest_model.pkl")

with open("./Models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("💧 Scaler saved to scaler.pkl")