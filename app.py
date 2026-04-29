import os
from src.preprocess import load_dataset
from src.feature_extraction import extract_features
from src.train_models import train_models
from src.realtime_camera import start_camera
import joblib

def train():
    print("Processing dataset and extracting features...")
    X_train, y_train, classes = load_dataset("dataset/train")

    from src.train_models import train_models
    train_models(X_train, y_train)

    print("Training completed.")

def camera():
    start_camera()

if __name__ == "__main__":
    choice = input("1: Train\n2: Start Camera\nChoose: ")

    if choice == "1":
        train()
    elif choice == "2":
        camera()