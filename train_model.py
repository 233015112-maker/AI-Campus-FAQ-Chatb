
import json
import os
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Step 1: Load the JSON file
with open("intents.json", "r", encoding="utf-8") as file:
    data = json.load(file)

# Step 2: Prepare questions and intent labels
questions = []
labels = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        questions.append(pattern)
        labels.append(intent["tag"])

# Step 3: Convert text into numerical features
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(questions)

# Step 4: Train the machine learning model
model = LogisticRegression(C=15.0, max_iter=1000)

model.fit(X, labels)

# Step 5: Create model folder
os.makedirs("model", exist_ok=True)

# Step 6: Save the trained model and vectorizer
joblib.dump(model, "model/chatbot_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("Model trained successfully!")
print("Total training questions:", len(questions))
print("Total intents:", len(set(labels)))
print("Model saved successfully!")
