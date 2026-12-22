# Flowers Assistant
IG.3513 Advanced Deep Learning project

Team 10 (TP Group 2)
Dataset: [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)

A multimodal assistant that combines an ML classifier, a DL classifier, an image generator and an LLM with RAG, integrated with LangChain in a Gradio app.

## Roles
1. Data pipeline, EDA, ML baseline, coordination - Damiano Spadaccini
2. Deep learning classifier
3. Generative model
4. RAG (Ollama)
5. LangChain + Gradio integration

## Setup

```bash
git clone <repo-url>
cd flowers-assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import flowers_data; flowers_data.download()"   # ~350 MB, only once
```

On Colab: clone the repo, `%cd flowers-assistant`, then `pip install -r requirements.txt` (torch is already installed).

## Data pipeline (`flowers_data.py`)

We use a stratified 70/15/15 split, saved in `split.csv`. It is the same for everyone:
- `train`: 5,732 images
- `val`: 1,228 images, to choose models and hyperparameters
- `test`: 1,229 images, only for the final results

Always use `get_split()`, do not split the data again in your notebook.

```python
from flowers_data import get_split, load_image, to_tensor, CLASS_NAMES, set_seed

set_seed()                              # SEED = 42
paths, labels = get_split("train")      # list of image paths, labels in 0..101
img = load_image(paths[0])              # PIL image, RGB
x = to_tensor(img)                      # (1, 3, 224, 224), ImageNet normalisation
print(CLASS_NAMES[labels[0]])
```

`preprocess` / `to_tensor` must be used for **every** classifier input (dataset images, uploaded images and generated images). Training augmentation goes on top of it.

## ML baseline (`classify_ml.py`)

SVM with colour, texture and shape features. It uses the same crop as `preprocess`, without normalisation. Training and results are in `notebooks/02_baseline_ml.ipynb`.

```python
from classify_ml import classify_ml

result = classify_ml(image)             # path or PIL image
print(result["label"], result["confidence"])
```

On the test set: accuracy 73.0%, macro F1 0.703, top-5 accuracy 88.6%.

`confidence` can be used to say when the model is not sure: above 0.75 it is right in 95% of the test images, below 0.25 only in 22%.

## Interfaces between components

- `classify_ml(image)`
	- Input: PIL image
	- Output: `{"class_id", "label", "confidence", "probs"}`
	- Role: 1
- `classify_dl(image)`
	- Input: PIL image
	- Output: `{"class_id", "label", "confidence", "probs"}`
	- Role: 2
- `generate(prompt, ref_image=None)`
	- Input: text (+ optional PIL image)
	- Output: PIL image
	- Role: 3
- `ask_rag(question, predicted_class=None)`
	- Input: text (+ optional class name)
	- Output: `{"answer", "sources"}`
	- Role: 4

`probs` is a list of 102 probabilities in the order of `CLASS_NAMES`.