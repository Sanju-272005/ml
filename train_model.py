import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Simple training data
texts = [
    "I am happy",
    "I feel sad",
    "I am angry",
    "I am scared",
    "I love this",
    "This is terrible"
]

labels = [
    "happy",
    "sad",
    "anger",
    "fear",
    "happy",
    "sad"
]

# Create pipeline
pipe_lr = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", LogisticRegression(max_iter=200))
])

# Train model
pipe_lr.fit(texts, labels)

# Save model
joblib.dump(pipe_lr, "emotion_detection.pkl")

print("✅ Model trained and saved successfully")
