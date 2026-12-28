# Evaluates the RAG on the questions in evaluation/rag_questions.csv.
# How to use it:
#   python evaluate_rag.py dev     # questions used to choose the prompts, k and the threshold
#   python evaluate_rag.py test    # questions only for the final results
# The answers are saved in evaluation/, so we can read them and look for invented facts.

from pathlib import Path
import sys

import pandas as pd
from tqdm import tqdm

from rag import TOP_K, ask_llm, ask_rag, retrieve

EVALUATION_DIR = Path(__file__).resolve().parent / "evaluation"

# numbers of passages to compare
K_VALUES = [1, 3, 5]

# the same LLM without the documents, to see how much they help
NO_RAG_PROMPT = """You are a flower assistant. Answer the question in 1 or 2 complete sentences.

Question: {question}
Answer:"""


# check if a text contains the expected words
# ";" separates words that must all be there, "|" words where one is enough
def contains(text, expected):
    text = text.lower()
    for group in expected.lower().split(";"):
        if not any(word in text for word in group.split("|")):
            return False
    return True


# ask a question to the RAG, with k passages for each flower
def evaluate_with_rag(row, k):
    predicted_class = row["predicted_class"] or None
    result = ask_rag(row["question"], predicted_class, k)

    # when the RAG refuses to answer, there are no sources
    refused = not result["sources"]

    # the documents do not have the answer: it is correct to refuse
    if row["type"] == "no answer":
        return {"correct": refused, "answer": result["answer"]}

    # retrieval: do the passages contain the answer?
    passages = retrieve(row["question"], predicted_class, k)
    text = " ".join(passage["text"] for passage in passages)
    return {
        "found": contains(text, row["evidence"]),
        "correct": not refused and contains(result["answer"], row["expected_words"]),
        "answer": result["answer"],
    }


# ask a question to the LLM alone
def evaluate_without_rag(row):
    question = row["question"]
    if row["predicted_class"]:
        question = f"{row['predicted_class']}: {question}"
    answer = ask_llm(NO_RAG_PROMPT.format(question=question))
    return {"correct": contains(answer, row["expected_words"]), "answer": answer}


if __name__ == "__main__":
    split = sys.argv[1]
    questions = pd.read_csv(EVALUATION_DIR / "rag_questions.csv", keep_default_na=False)
    questions = questions[questions["split"] == split].drop(columns="split")
    answerable = questions[questions["type"] != "no answer"]

    results = []
    for k in K_VALUES:
        for _, row in tqdm(questions.iterrows(), total=len(questions), desc=f"k = {k}"):
            results.append({"version": f"k = {k}", **row, **evaluate_with_rag(row, k)})

    # without the documents we can check only the questions with an answer
    for _, row in tqdm(answerable.iterrows(), total=len(answerable), desc="without RAG"):
        results.append({"version": "without RAG", **row, **evaluate_without_rag(row)})

    results = pd.DataFrame(results)
    results.to_csv(EVALUATION_DIR / f"rag_results_{split}.csv", index=False)

    # one row for each version, one column for each measure
    is_refusal = results["type"] == "no answer"
    summary = pd.DataFrame({
        "passage found": results[~is_refusal].groupby("version")["found"].mean(),
        "correct answers": results[~is_refusal].groupby("version")["correct"].mean(),
        "correct refusals": results[is_refusal].groupby("version")["correct"].mean(),
    })
    print(f"\n{len(answerable)} questions with an answer in the documents, {len(questions) - len(answerable)} without")
    print(summary.astype(float).round(2))

    print(f"\nCorrect answers for each type of question, with k = {TOP_K}")
    final = results[results["version"] == f"k = {TOP_K}"]
    print(final.groupby("type")["correct"].agg(["sum", "count"]))
