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

## RAG (`rag.py`)

Answers questions about the flowers, the dataset and the classifiers. It finds the useful passages in `knowledge_base/` and gives them to a small LLM. Both models run on your computer with Ollama: `all-minilm` for the embeddings and `gemma3:1b` for the answers. LangChain connects them to the Chroma index.

Setup, only once: install [Ollama](https://ollama.com/download), open it, then

```bash
pip install -r requirements.txt
ollama pull all-minilm       # 45 MB, for the search
ollama pull gemma3:1b        # 815 MB, for the answers
python build_index.py        # creates chroma_db/, run it again after every change in knowledge_base/
```

```python
from classify_dl import classify_dl
from rag import ask_rag

label = classify_dl(image)["label"]             # for example "foxglove", classify_ml works too
result = ask_rag("Is it poisonous?", predicted_class=label)
print(result["answer"])
for source in result["sources"]:
    print(source["class_name"], "-", source["section"], "-", source["source"])
```

- Without `predicted_class`, write the name of the flower in the question. The questions must be in English.
- `sources` are the passages given to the LLM. Each one is a dictionary with `text`, `similarity`, `class_name`, `section` and `source` (a link or a file). Show them in the app under the answer: they are the information that supports it.
- When the documents do not have the answer, `sources` is empty and `answer` says so.

### Knowledge base

- One document for each class, with texts from Wikipedia (CC BY-SA 4.0), downloaded by `build_knowledge_base.py`. The page of each class was chosen by looking at its photos.
- `classes.csv`: plant, family, number of images and notes about the label.
- `similar_flowers.csv`: differences between flowers that look alike. Add here the pairs that our classifiers confuse.
- `dataset.md` and `classifiers.md`: information about the project. Update `classifiers.md` if a classifier changes.

In 4 classes the photos show a different plant from the label: `watercress` (garden nasturtium), `ball moss` (*Wallisia cyanea*), `pelargonium` (*Alyogyne huegelii*) and `orange dahlia` (*Tithonia rotundifolia*). Their documents are about the plant in the photos.

### Results

`python evaluate_rag.py test` asks 54 questions: 46 have the answer in the documents, 8 do not. An answer is correct if it contains the expected words.

| Version | Passage found | Correct answers | Correct refusals |
|---|---|---|---|
| 1 passage for each flower | 74% | 63% | 8 of 8 |
| **3 passages (used)** | 87% | **74%** | 8 of 8 |
| 5 passages | 96% | 70% | 8 of 8 |
| LLM without documents | - | 17% | - |

The `dev` questions were used to choose the prompts and the settings. The answers to the `test` questions also showed three errors, which we corrected, so the test is not completely independent. The 12 description questions were added later and used only at the end. All the answers are in `evaluation/`.

Limits:
- It works best with questions about one flower: 11 of 12 descriptions and 14 of 16 details are correct.
- The LLM is small. Sometimes the right passage is found, but the answer is wrong or missing.
- Comparisons are less reliable: 2 of 5 are correct.
- Without the name of a flower it does not find small details, for example "Which flower is on the Austrian euro coins?": 0 of 4 are correct.
- 7 of the 39 answers given in the test contain a wrong fact, for example "The spring crocus is taller than the garden phlox" (it is 10–15 cm, the garden phlox up to 120 cm). Always show the sources.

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