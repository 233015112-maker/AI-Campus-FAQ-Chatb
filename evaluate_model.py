
import json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the dataset
with open("intents.json", "r", encoding="utf-8") as file:
    data = json.load(file)

questions = []
labels = []

# Collect questions and their intent tags
for intent in data["intents"]:
    for pattern in intent["patterns"]:
        questions.append(pattern)
        labels.append(intent["tag"])

# Divide data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    questions,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# Convert text into numerical features
vectorizer = TfidfVectorizer()
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# Train the model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vectorized, y_train)

# Make predictions
predictions = model.predict(X_test_vectorized)

# Evaluate the model
print("Model Evaluation Results")
print("------------------------")

print("Accuracy:", accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
