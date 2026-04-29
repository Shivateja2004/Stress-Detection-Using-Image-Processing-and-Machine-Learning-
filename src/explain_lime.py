import lime
import lime.lime_image
import numpy as np
from skimage.segmentation import mark_boundaries

def explain_prediction(model, image):

    explainer = lime.lime_image.LimeImageExplainer()

    explanation = explainer.explain_instance(
        image,
        model.predict,
        top_labels=1,
        hide_color=0,
        num_samples=1000
    )

    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],
        positive_only=True,
        num_features=5,
        hide_rest=False
    )

    return mark_boundaries(temp / 255.0, mask)