# Creates the index of the knowledge base, in the folder chroma_db/.

from pathlib import Path
import re

import pandas as pd
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

PROJECT_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = PROJECT_DIR / "knowledge_base"
INDEX_DIR = PROJECT_DIR / "chroma_db"
COLLECTION_NAME = "flowers"

# all-MiniLM-L6-v2, the same model as in the RAG lab, but it runs in Ollama
EMBEDDING_MODEL = "all-minilm"

# the embedding model reads at most 256 tokens, the rest of a text is ignored
# with 100 words we always stay below this limit
CHUNK_WORDS = 100

# class name of the documents that are not about one flower
GENERAL = "general"

# section with the numbers of a class in the dataset
NUMBERS = "Number of images"


# open the index, it is empty if it was never created
# LangChain connects the two parts: Ollama makes the embeddings, Chroma saves them and searches
def open_index():
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=str(INDEX_DIR),
        # cosine: the distance is 1 - cosine similarity
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


# split a text in chunks of about CHUNK_WORDS words, without cutting the sentences
def split_text(text):
    chunks = []
    current = ""
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        # the chunk is full, start a new one
        if current and len(current.split()) + len(sentence.split()) > CHUNK_WORDS:
            chunks.append(current)
            current = ""
        current = f"{current} {sentence}".strip()
    chunks.append(current)
    return chunks


# one chunk of the index, with its metadata
# the text starts with the name of the flower and of the section,
# otherwise a sentence like "It grows up to 2 m tall" says nothing alone
def make_chunk(class_name, name, section, text, source):
    return {
        "text": f"{name} - {section}: {text.strip()}",
        "class_name": class_name,
        "section": section,
        "source": source,
    }


# read a document and return its chunks
def read_document(file, plants):
    text = file.read_text(encoding="utf-8")
    title = re.search(r"^# (.+)$", text, flags=re.MULTILINE).group(1)
    source = re.search(r"^Source: (.+)$", text, flags=re.MULTILINE).group(1)

    if title in plants:
        class_name = title
        name = f"{title} ({plants[title]})"
    else:
        class_name = GENERAL
        name = title

    chunks = []
    for part in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
        section, body = part.split("\n", 1)
        for chunk in split_text(body):
            chunks.append(make_chunk(class_name, name, section, chunk, source))
    return chunks


# write two short chunks for each class with the data in classes.csv:
# the plant in the photos, and the numbers of the class in the dataset
def describe_classes(classes):
    source = "knowledge_base/classes.csv"
    chunks = []
    for class_id, row in classes.iterrows():
        class_name = row["class_name"]
        name = f"{class_name} ({row['plant']})"

        plant = (
            f"The class label '{class_name}' means that the plant in the photos is {row['plant']}, "
            f"of the family {row['family']}. {row['note']}"
        )
        numbers = (
            f"The class '{class_name}' has {row['images']} images (photos) in the Oxford Flowers 102 dataset. "
            f"Its class number in this project is {class_id}."
        )
        chunks.append(make_chunk(class_name, name, "Plant and label", plant, source))
        chunks.append(make_chunk(class_name, name, NUMBERS, numbers, source))
    return chunks


# write the differences between two similar flowers, one chunk for each of them
def describe_similar_flowers(pairs, plants):
    source = "knowledge_base/similar_flowers.csv"
    chunks = []
    for _, row in pairs.iterrows():
        for flower, other in [(row["flower_1"], row["flower_2"]), (row["flower_2"], row["flower_1"])]:
            name = f"{flower} ({plants[flower]})"
            text = f"The {flower} can be confused with the {other}. {row['differences']}"
            chunks.append(make_chunk(flower, name, "How to distinguish it from similar classes", text, source))
    return chunks


# read all the documents and save their chunks in the index
def build_index():
    classes = pd.read_csv(KNOWLEDGE_DIR / "classes.csv", keep_default_na=False)
    pairs = pd.read_csv(KNOWLEDGE_DIR / "similar_flowers.csv")
    plants = dict(zip(classes["class_name"], classes["plant"]))

    chunks = describe_classes(classes) + describe_similar_flowers(pairs, plants)
    for file in sorted(KNOWLEDGE_DIR.glob("*.md")):
        chunks += read_document(file, plants)

    # delete the old index, so removed documents do not stay in it
    index = open_index()
    index.reset_collection()

    # this also turns the texts into vectors
    texts = [chunk.pop("text") for chunk in chunks]
    ids = [str(i) for i in range(len(texts))]
    index.add_texts(texts, metadatas=chunks, ids=ids)
    return index


if __name__ == "__main__":
    index = build_index()
    print("Index ready:", len(index.get()["ids"]), "chunks")
