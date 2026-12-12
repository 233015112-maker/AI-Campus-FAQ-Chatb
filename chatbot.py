
import json
import joblib
import random

# Load trained model
model = joblib.load("model/chatbot_model.pkl")

# Load TF-IDF vectorizer
vectorizer = joblib.load("model/vectorizer.pkl")

# Load questions and answers
with open("intents.json", "r", encoding="utf-8") as file:
    data = json.load(file)


# Function to get chatbot response
def get_response(user_message):

    # Convert user message into numbers
    user_message = vectorizer.transform([user_message])

    # Predict the intent
    prediction = model.predict(user_message)[0]

    # Get prediction confidence
    probabilities = model.predict_proba(user_message)[0]
    confidence = max(probabilities)

    # Fallback for unknown questions
    if confidence < 0.18:
        return "Sorry, I couldn't understand your question. Could you please rephrase it?"

    # Find matching intent
    for intent in data["intents"]:

        if intent["tag"] == prediction:

            # Select a random response
            return random.choice(intent["responses"])

    return "Sorry, I couldn't find an answer."


# Test the chatbot
if __name__ == "__main__":

    while True:

        message = input("You: ")

        if message.lower() in ["exit", "quit"]:
            print("Chatbot: Goodbye!")
            break

        response = get_response(message)

        print("Chatbot:", response)
