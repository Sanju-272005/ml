import joblib

pipe_lr = joblib.load("emotion_detection.pkl")

text = ["I am feeling very happy today"]
prediction = pipe_lr.predict(text)

print("Predicted Emotion:", prediction[0])
