# src/preprocess.py

import os
import cv2
import numpy as np
from src.feature_extraction import extract_features

IMG_SIZE = 224


def load_dataset(data_dir):

    features_list = []
    labels = []

    class_names = os.listdir(data_dir)

    for label in class_names:
        path = os.path.join(data_dir, label)

        if not os.path.isdir(path):
            continue

        for img_name in os.listdir(path):

            img_path = os.path.join(path, img_name)

            image = cv2.imread(img_path)

            if image is None:
                continue

            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
            image = image.astype("float32")

            image = np.expand_dims(image, axis=0)

            # Extract VGG features immediately
            features = extract_features(image)

            features_list.append(features[0])
            labels.append(label)

    features_array = np.array(features_list, dtype="float32")
    labels_array = np.array(labels)

    print("Total samples processed:", len(features_array))

    return features_array, labels_array, class_names