
import joblib

# Load trained model and vectorizer
model = joblib.load("model/chatbot_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

questions = [
    "Where is EDU located?",
    "Does EDU offer CSE?",
    "How can I apply for admission?",
    "Does EDU offer scholarships?",
    "Does EDU have a cafeteria?",
    "Who are the faculty members?",
    "What are the library opening hours?",
    "asdfghjkl random question",
"What is the weather today?",
"Who is the president of Bangladesh?",
"Tell me a joke"
]

threshold = 0.18

for question in questions:

    X = vectorizer.transform([question])

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    confidence = max(probabilities)

    print("\nQuestion:", question)
    print("Predicted intent:", prediction)
    print("Confidence:", round(confidence, 4))
    print("Threshold:", threshold)
    print("Accepted:", confidence >= threshold)
