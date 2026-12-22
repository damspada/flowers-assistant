# Creates split.csv: 70% train, 15% val, 15% test.
# Already done, no need to run it again.

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

from flowers_data import DATA_DIR, SEED, SPLIT_FILE, download

download()
folder = DATA_DIR / "flowers-102"

# ids of all the images, from the official split
split_file = loadmat(folder / "setid.mat", squeeze_me=True)
ids = np.concatenate([split_file["trnid"], split_file["valid"], split_file["tstid"]])

# labels of all the images
labels_file = loadmat(folder / "imagelabels.mat", squeeze_me=True)
all_labels = labels_file["labels"]

# ids start from 1, the array from 0
labels = all_labels[ids - 1]

# 70% train, 30% for val and test
# stratify keeps the same class proportions in each split
train_ids, temp_ids, train_labels, temp_labels = train_test_split(
    ids, labels, test_size=0.3, random_state=SEED, stratify=labels
)

# half of the 30% is val, the other half is test
val_ids, test_ids = train_test_split(
    temp_ids, test_size=0.5, random_state=SEED, stratify=temp_labels
)

# one row per image
rows = []
for i in train_ids:
    rows.append({"image_id": i, "split": "train"})
for i in val_ids:
    rows.append({"image_id": i, "split": "val"})
for i in test_ids:
    rows.append({"image_id": i, "split": "test"})

table = pd.DataFrame(rows)
table.to_csv(SPLIT_FILE, index=False)
print("train:", len(train_ids), "val:", len(val_ids), "test:", len(test_ids))
