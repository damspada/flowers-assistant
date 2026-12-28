# Flower classifiers of this project

Source: README.md, classify_ml.py and notebooks/train_ResNet_official.ipynb of the project

## Baseline classifier

The baseline classifier (ML baseline) is an SVM, a traditional machine learning model. It can recognise 102 types of flowers. It does not look at the image directly: it uses numbers that describe the colour, the texture and the shape of the flower. The colour is measured with HSV histograms, the texture with LBP and the shape with HOG. On the test images the accuracy of the baseline is 73.0% and the macro F1 is 0.703. The right class is among the first five predictions in 88.6% of the images.

## Deep learning classifier

The deep learning classifier is a ResNet34, a neural network. It learns by itself which features of the photos are useful. It was first trained on ImageNet, a large collection of photos of all kinds, and then adapted to our 102 types of flowers (fine-tuning). On the test images the accuracy of the deep learning classifier (ResNet34) is 97.5% and the macro F1 is 0.973.

## Comparison of the two classifiers

This project uses two classifiers: the baseline classifier (SVM) and the deep learning classifier (ResNet34). The deep learning classifier is better. Accuracy on the same test images: 73.0% for the baseline, 97.5% for the deep learning classifier. Macro F1: 0.703 for the baseline, 0.973 for the deep learning classifier. A CNN trained only on our flowers reached 77.2%, so it helps to start from a network that was already trained on ImageNet.

## Confidence

The confidence is the probability that the classifier gives to its prediction. A high confidence means that the prediction is usually right: with a confidence above 0.75 (75%), the baseline classifier is right in 95% of the test images. A low confidence means that the prediction should not be trusted: with a confidence below 0.25 (25%), the baseline classifier is right only in 22% of the test images. The deep learning classifier is right in 99.9% of the test images with a confidence above 0.75, and in 70% with a confidence below 0.25.

## Why the classifier can confuse two flowers

The classifier can confuse two flowers when they have a similar colour, texture and shape in the photos. This is common for flowers of the same family, but it can also happen with plants that are not related. The light, the background and the angle of the photo can make the difference even harder to see.
