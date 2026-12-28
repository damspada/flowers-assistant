# RAG: answers questions about the flowers with the documents in knowledge_base/.
# Ollama must be running, and the model must be downloaded: ollama pull gemma3:1b
# How to use it:
#   from rag import ask_rag
#   result = ask_rag("Is it poisonous?", predicted_class="foxglove")
#   print(result["answer"], result["sources"])
# To try it from the terminal:
#   python rag.py "Is it poisonous?" "foxglove"

import re
import sys

import chromadb
import ollama

from build_index import COLLECTION_NAME, GENERAL, INDEX_DIR, NUMBERS, build_index, load_embedding_model
from flowers_data import CLASS_NAMES, SEED

# small model, it also works on a laptop with 8 GB of memory
LLM_MODEL = "gemma3:1b"

# number of passages to find for each flower
TOP_K = 3

# without a flower we search in the documents of all the flowers
# a passage with a lower cosine similarity is not about the question
MIN_SIMILARITY = 0.45

# words of the questions about the classifiers, and about the project in general
CLASSIFIER_WORDS = r"classifier|model|prediction|confiden|accura|baseline|svm|cnn|resnet|neural|deep learning"
PROJECT_WORDS = CLASSIFIER_WORDS + r"|recogni|dataset|split|class|label|image|photo|picture"

# a question with only these words asks for a description, not for a detail:
# "What is this flower?", "Tell me about the dataset", "What distinguishes this class from similar classes?"
DESCRIPTION_WORDS = set((
    "a about an are can characteristics class classes classifier dataset describe different distinguish "
    "distinguishes do does domain flower flowers from give i image information is it kind know knowledge me "
    "model more of other photo plant relevant similar some something species tell the this to type what which you"
).split())

NO_ANSWER = "I don't have enough information in my documents to answer this question."
NO_FLOWER = "I don't know which flower you mean. Write its name, or upload a photo to classify it."

PROMPT = """You are a flower assistant. Answer the question using only the passages below.
If the passages do not contain the answer, write only: NOT FOUND
Otherwise write 1 or 2 complete sentences, with the details of the passages. Do not add other facts.

Passages:
{passages}

Question: {question}
Answer:"""

# with the first prompt a small model often says NOT FOUND to these questions
DESCRIBE_PROMPT = """You are a flower assistant. Answer the question using only the passages below. Do not add other facts.
Write 2 complete sentences about the {topic}: what it is (for a flower, also its family), then its main features.

Passages:
{passages}

Question: {question}
Answer:"""

COMPARE_PROMPT = """You are a flower assistant. Compare the flowers using only the passages below. Do not add other facts.
Write 2 or 3 complete sentences: what the passages say about each flower ({topic}), then the answer to the question.

Passages:
{passages}

Question: {question}
Answer:"""

# they are loaded only once, at the first question
embedding_model = None
collection = None


# load the embedding model and the index
def load_index():
    global embedding_model, collection
    if collection is None:
        # the first time the index must be created
        if not INDEX_DIR.exists():
            build_index()
        embedding_model = load_embedding_model()
        collection = chromadb.PersistentClient(path=INDEX_DIR).get_collection(COLLECTION_NAME)


# find the flowers of the question: the one of the image, and the ones named in the text
# it also returns the question with the word "plant" instead of the names: when we search
# in the documents of one flower, its name is everywhere and does not help
def find_classes(question, predicted_class=None):
    question = question.lower().replace("-", " ").replace("’", "'")
    classes = []
    if predicted_class:
        classes.append(predicted_class.lower())

    # long names first, so "english marigold" is not taken for "marigold"
    for class_name in sorted(CLASS_NAMES, key=len, reverse=True):
        name = class_name.replace("-", " ").strip("?")

        # the name can also be plural: roses, lotuses, water lilies
        if name.endswith("y"):
            pattern = rf"\b{name[:-1]}(y|ies)\b"
        else:
            pattern = rf"\b{name}(s|es)?\b"

        if re.search(pattern, question):
            question = re.sub(pattern, "plant", question)
            if class_name not in classes:
                classes.append(class_name)
    return classes, question


# check if the question is about a flower without a name: "What is in my photo?", "Is it poisonous?"
def is_unnamed_flower(question):
    question = question.lower()

    # a photo or a flower that we do not know, also in "What does the model see in my photo?"
    unknown_flower = [
        r"\b(my|this) (photo|picture|image|flower|plant)\b",
        r"\b(flower|plant) is (it|this)\b",
        r"\bupload",
    ]
    if any(re.search(words, question) for words in unknown_flower):
        return True

    # the question is about the project: "Which features of the image does the classifier use?"
    if re.search(CLASSIFIER_WORDS + "|dataset", question):
        return False
    if re.search(r"\bthe (photo|picture|image)\b", question):
        return True

    # "it" is clear if the question has another subject: "Which flower turns its head to the sun?"
    has_pronoun = re.search(r"\b(it|its|this)\b", question)
    has_subject = re.search(r"\b(flower|plant)", question)
    return bool(has_pronoun and not has_subject)


# check if the question asks for a description, like "What is this flower?"
def wants_description(text):
    words = re.findall(r"[a-z]+", text)
    return all(word in DESCRIPTION_WORDS for word in words)


# find the k passages most similar to a text
# where selects the passages to search in, for example only those of one class
def search(text, k, where=None):
    embedding = embedding_model.encode(text, normalize_embeddings=True)
    result = collection.query(query_embeddings=[embedding], n_results=k, where=where)

    passages = []
    for document, metadata, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        passages.append({"text": document, "similarity": round(1 - distance, 3), **metadata})
    return passages


# find the passages that can answer the question
def retrieve(question, predicted_class=None, k=TOP_K):
    load_index()
    classes, text = find_classes(question, predicted_class)
    passages = []

    # the documents about the dataset and the classifiers, only if the question needs them
    # they go first: a small model gives more importance to the last passages
    project_words = CLASSIFIER_WORDS if classes else PROJECT_WORDS
    if re.search(project_words, text):
        passages += search(text, 1 if classes else k, {"class_name": GENERAL})

    # the numbers of a class are useful only if the question asks for them:
    # "How many images does it have?", but not "How many petals does it have?"
    no_numbers = {"section": {"$ne": NUMBERS}}
    asks_numbers = re.search(r"how many|number", text) and re.search(PROJECT_WORDS, text)

    # no flower: search in the documents of all the flowers
    # we take more passages, because the answer can be about several flowers
    if not classes:
        found = search(text, 2 * k, {"$and": [{"class_name": {"$ne": GENERAL}}, no_numbers]})
        return passages + [passage for passage in found if passage["similarity"] >= MIN_SIMILARITY]

    # to compare or describe the flowers we need their main features
    if len(classes) > 1:
        text += " Family, flowers and leaves."
    elif wants_description(text):
        text += " The family of the plant, its flowers and its leaves."

    # one search for each flower, only in its documents, so we have passages about all of them
    for class_name in classes:
        where = {"class_name": class_name}
        if not asks_numbers:
            where = {"$and": [where, no_numbers]}
        passages += search(text, k, where)
    return passages


# send a prompt to the LLM and return its answer
def ask_llm(prompt):
    request = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": 0, "seed": SEED, "num_predict": 250},
    }
    try:
        response = ollama.chat(**request)
    except ollama.ResponseError as error:
        # 500 = the model stopped working (rare, with long prompts)
        # Ollama starts it again by itself, so we can try once more
        if error.status_code != 500:
            raise
        response = ollama.chat(**request)
    return response.message.content.strip()


# answer a question, and return also the passages used for the answer
# predicted_class: the class given by a classifier, if the question is about an image
# k: number of passages to find for each flower
def ask_rag(question, predicted_class=None, k=TOP_K):
    classes, text = find_classes(question, predicted_class)

    # the LLM cannot see the image: without the class it would invent one
    if not classes and is_unnamed_flower(question):
        return {"answer": NO_FLOWER, "sources": []}

    # nothing similar in the documents: do not ask the LLM, it would invent
    sources = retrieve(question, predicted_class, k)
    if not sources:
        return {"answer": NO_ANSWER, "sources": []}

    # choose the instructions for the LLM
    if len(classes) > 1 or (classes and "confus" in text):
        prompt = COMPARE_PROMPT
    elif wants_description(text):
        prompt = DESCRIBE_PROMPT
    else:
        prompt = PROMPT

    # "Is it poisonous?" does not say which flower, so we add its name
    if predicted_class:
        question = f"{predicted_class}: {question}"

    topic = ", ".join(classes) or "subject of the question"
    passages = "\n".join(f"- {source['text']}" for source in sources)
    answer = ask_llm(prompt.format(topic=topic, passages=passages, question=question))

    # sometimes the LLM explains that the answer is missing, instead of writing NOT FOUND
    if answer.upper().startswith("NOT FOUND") or re.search(r"passages? (do|does)( not|n.t)", answer.lower()):
        return {"answer": NO_ANSWER, "sources": []}

    # other times it writes NOT FOUND after a good answer, or repeats it: "Here are two sentences..."
    answer = answer.replace("NOT FOUND", "").split("\n\nHere are")[0]
    return {"answer": answer.strip(), "sources": sources}


if __name__ == "__main__":
    # the question and, if there is one, the predicted class
    result = ask_rag(*sys.argv[1:3])
    print(result["answer"])
    for source in result["sources"]:
        print(f"- {source['class_name']}, {source['section']} ({source['similarity']}): {source['source']}")
