import cv2
import os
import joblib
import numpy as np
from tensorflow.keras.applications.vgg16 import preprocess_input
from src.feature_extraction import base_model


# -------------------------------------------------
# Emotion → Stress Percentage Mapping
# -------------------------------------------------
def get_stress_score(emotion):

    stress_map = {
        "happy": 10,
        "neutral": 20,
        "sad": 60,
        "surprise": 50,
        "angry": 85,
        "fear": 90,
        "disgust": 80
    }

    return stress_map.get(emotion.lower(), 0)


# -------------------------------------------------
# Start Camera
# -------------------------------------------------
def start_camera():

    # Check if trained model exists
    if not os.path.exists("models/best_model.pkl"):
        raise FileNotFoundError("Model not found. Train first using option 1.")

    if not os.path.exists("models/label_encoder.pkl"):
        raise FileNotFoundError("Label encoder not found. Train first.")

    # Load model and encoder
    model = joblib.load("models/best_model.pkl")
    le = joblib.load("models/label_encoder.pkl")

    print("Model loaded successfully.")

    # OpenCV face detector
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot access webcam.")
        return

    print("Press 'q' to exit camera.")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(30, 30)
        )

        for (x, y, w, h) in faces:

            face_img = frame[y:y+h, x:x+w]

            try:
                face_img = cv2.resize(face_img, (224, 224))
            except:
                continue

            face_img = np.expand_dims(face_img, axis=0)
            face_img = preprocess_input(face_img)

            # Extract VGG16 features
            features = base_model.predict(face_img, verbose=0)

            # Predict emotion
            pred = model.predict(features)

            # Convert numeric label → emotion name
            pred_label = int(pred[0])
            emotion = le.inverse_transform([pred_label])[0]

            # Stress percentage
            stress_score = get_stress_score(emotion)

            # Stress level
            if stress_score < 30:
                stress_level = "Low"
            elif stress_score < 70:
                stress_level = "Medium"
            else:
                stress_level = "High"

            # Confidence
            confidence = 0
            if hasattr(model, "predict_proba"):
                confidence = np.max(model.predict_proba(features)) * 100

            # Draw face box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

            # Mood text
            cv2.putText(frame,
                        f"Mood: {emotion}",
                        (x, y-50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,255,0),
                        2)

            # Stress text
            cv2.putText(frame,
                        f"Stress: {stress_level} ({stress_score}%)",
                        (x, y-25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,255,0),
                        2)

            # Confidence text
            cv2.putText(frame,
                        f"Confidence: {confidence:.2f}%",
                        (x, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0,255,0),
                        2)

        cv2.imshow("Real-Time Stress & Mood Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()