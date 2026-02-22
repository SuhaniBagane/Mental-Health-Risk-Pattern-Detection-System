import matplotlib.pyplot as plt

moods = [
    "I feel stressed and tired",
    "Today was productive and happy",
    "I am feeling anxious",
    "Feeling calm and relaxed",
    "I am very stressed about exams",
    "I feel happy today",
    "I am tired but productive"
]

stress_words = ["stressed", "tired", "anxious"]
positive_words = ["happy", "productive", "calm", "relaxed"]

stress_scores = []
positive_scores = []

for entry in moods:
    words = entry.lower().split()

    stress = sum(1 for word in words if word in stress_words)
    positive = sum(1 for word in words if word in positive_words)

    stress_scores.append(stress)
    positive_scores.append(positive)

    print("\nText:", entry)
    print("Stress:", stress, "| Positive:", positive)

# 📊 Graph mood trends
plt.figure()
plt.plot(stress_scores, marker='o', label="Stress")
plt.plot(positive_scores, marker='o', label="Positive")
plt.title("Mood Trend Over Time")
plt.xlabel("Day Index")
plt.ylabel("Score")
plt.legend()
plt.show()
from sklearn.linear_model import LogisticRegression

# Create labels manually (0 = safe, 1 = risk)
labels = [1, 0, 1, 0, 1, 0, 1]

# Combine features
X = list(zip(stress_scores, positive_scores))
y = labels

# Train model
model = LogisticRegression()
model.fit(X, y)

# Predict new case
new_data = [[2, 0]]  # high stress, no positive
prediction = model.predict(new_data)

print("\nBurnout Risk Prediction (1 = High Risk):", prediction[0])
import joblib

# Save model
joblib.dump(model, "mental_health_model.pkl")

print("\nMental health model saved!")

# Load and test
loaded_model = joblib.load("mental_health_model.pkl")

new_case = [[3, 0]]
prediction = loaded_model.predict(new_case)

print("Loaded Model Prediction:", prediction[0])