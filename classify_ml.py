# ML classifier: SVM with colour, texture and shape features.
# It is trained in notebooks/02_baseline_ml.ipynb
# How to use it:
#   from classify_ml import classify_ml
#   result = classify_ml("flower.jpg")

from pathlib import Path

import joblib
import numpy as np
from skimage.feature import hog, local_binary_pattern
from torchvision import transforms

from flowers_data import CLASS_NAMES, IMAGE_SIZE, load_image

# file with the trained model
MODEL_FILE = Path(__file__).resolve().parent / "models" / "svm_baseline.joblib"

# the model is loaded only once, at the first prediction
svm_model = None


# resize and take the center (224x224)
# keep it equal to preprocess in flowers_data
def prepare_image(image):
    image = load_image(image)
    image = transforms.Resize(256)(image)
    image = transforms.CenterCrop(IMAGE_SIZE)(image)
    return image


# colour: how many pixels there are of each colour
def get_colour(hsv_image):
    # one row for each pixel, with hue, saturation and value
    pixels = hsv_image.reshape(-1, 3)

    # divide hue in 12 intervals, saturation in 4, value in 4
    # and count the pixels in each combination (12*4*4 = 192)
    limits = [(0, 256), (0, 256), (0, 256)]
    histogram, _ = np.histogramdd(pixels, bins=(12, 4, 4), range=limits)

    # use fractions, so the number of pixels does not matter
    histogram = histogram.flatten() / len(pixels)

    # with the square root the most common colours count less
    return np.sqrt(histogram)


# texture: LBP compares each pixel with the pixels around it
def get_texture(gray_image):
    all_histograms = []

    # radius = distance from the pixel, small for fine details
    for radius in [1, 2, 3]:
        n_neighbours = 8 * radius
        lbp_image = local_binary_pattern(gray_image, n_neighbours, radius, method="uniform")

        # LBP gives a number from 0 to n_neighbours + 1, count each one
        n_values = n_neighbours + 2
        histogram, _ = np.histogram(lbp_image, bins=n_values, range=(0, n_values))

        # same steps as for the colour
        histogram = histogram / gray_image.size
        all_histograms.append(np.sqrt(histogram))

    return np.concatenate(all_histograms)


# shape: HOG looks at the direction of the edges in each part of the image
def get_shape(gray_image):
    return hog(
        gray_image,
        orientations=9,
        pixels_per_cell=(32, 32),
        cells_per_block=(2, 2),
    )


# from one image to a vector of 1734 numbers
def extract_features(image):
    image = prepare_image(image)
    hsv_image = np.array(image.convert("HSV"))
    gray_image = np.array(image.convert("L"))

    # central square (112x112), where there is less background
    hsv_center = hsv_image[56:168, 56:168]

    colour = get_colour(hsv_image)              # 192 numbers
    colour_center = get_colour(hsv_center)      # 192
    texture = get_texture(gray_image)           # 54
    shape = get_shape(gray_image)               # 1296

    return np.concatenate([colour, colour_center, texture, shape])


# predict the flower in one image (path or PIL image)
def classify_ml(image):
    global svm_model
    if svm_model is None:
        svm_model = joblib.load(MODEL_FILE)

    # the model expects a list of images, we have only one
    features = extract_features(image)
    probabilities = svm_model.predict_proba([features])[0]

    # the predicted class has the highest probability
    class_id = int(np.argmax(probabilities))

    return {
        "class_id": class_id,
        "label": CLASS_NAMES[class_id],
        "confidence": float(probabilities[class_id]),
        "probs": probabilities.tolist(),
    }
