# Oxford Flowers 102 dataset

Source: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/ and notebooks/01_eda.ipynb of the project

## Overview

Oxford Flowers 102 is a dataset for image classification: the images are photos of flowers, and the classes are 102 types of flowers. The dataset has 102 flower classes, with 40 to 258 photos for each class. The dataset has 8,189 images, so there are 8,189 photos. It was created by Maria-Elena Nilsback and Andrew Zisserman of the Visual Geometry Group, University of Oxford. They presented it in 2008 in the paper "Automated flower classification over a large number of classes". The flowers were chosen because they commonly occur in the United Kingdom.

## Number of images

The dataset has 8,189 images in total. Each class of the dataset has between 40 and 258 images, about 80 on average, so the classes are not balanced. The largest class is petunia, with 258 images, followed by passion flower (251), wallflower (196) and water lily (194). The smallest classes, with 40 images each, are pink primrose, canterbury bells, moon orchid, fire lily, prince of wales feathers, mexican aster and bolero deep blue.

## Size and preparation of the images

The images are JPEG photos in colour (RGB), and their size is not always the same: in 95.6% of them the shorter side is 500 pixels. All the images are prepared in the same way before the classification: the shorter side is resized to 256 pixels, and a square of 224 x 224 pixels is cut from the centre.

## Duplicate images

A few photos are in the dataset twice: we found 16 pairs of duplicate images, and 7 of them are lotus. Only 4 of the 1,229 test images have a copy in the training images, so the effect on the results is very small.

## Difficulty

The images have large variations of scale, pose and light. Some classes contain flowers that look very different from each other, for example in colour. There are also several classes that look very similar to each other.

## Split

This project does not use the official split of the dataset. All the 8,189 images were divided again, with the same proportion of classes in each part: 70% for training (5,732 images), 15% for validation (1,228 images) and 15% for the final test (1,229 images). The reason is that the official split has only 1,020 training images, 10 for each class, which is too few for this project.

## Wrong or misleading labels

Some labels of the dataset are wrong. Four classes have a misleading label, because the label does not match the plant in the photos: watercress shows garden nasturtiums, ball moss shows Wallisia cyanea, pelargonium shows lilac hibiscus (Alyogyne huegelii) and orange dahlia shows Mexican sunflowers (Tithonia rotundifolia). We noticed it by looking at the photos of these classes. There is also a single photo of a foxglove with the label ball moss.
