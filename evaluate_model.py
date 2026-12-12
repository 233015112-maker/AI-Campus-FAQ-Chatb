
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

with open("intents.json", "r", encoding="utf-8") as file:
    data = json.load(file)

questions = []
labels = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        questions.append(pattern)
        labels.append(intent["tag"])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

c_values = [10.0, 15.0, 20.0, 30.0]

print("Logistic Regression Comparison")
print("--------------------------------")

for c in c_values:

    model = make_pipeline(
        TfidfVectorizer(),
        LogisticRegression(C=c, max_iter=1000)
    )

    scores = cross_val_score(
        model,
        questions,
        labels,
        cv=cv,
        scoring="accuracy"
    )

    print("C =", c)
    print("Average accuracy:", round(scores.mean() * 100, 2), "%")
    print()
