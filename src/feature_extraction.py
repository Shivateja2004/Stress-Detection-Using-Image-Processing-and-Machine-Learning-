import numpy as np
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.models import Model

base_model = VGG16(weights="imagenet", include_top=False, pooling="avg")

def extract_features(images):
    images = preprocess_input(images)
    features = base_model.predict(images, verbose=1)
    return features