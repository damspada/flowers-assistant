# Creates the documents of the knowledge base: one file for each flower class.
# Already done, no need to run it again (it takes about 10 minutes).
#
# The texts come from Wikipedia. The page of each class was chosen by hand,
# looking at the photos of the class, and is saved in knowledge_base/classes.csv
# To download a document again, delete its file and run this script.

from pathlib import Path
import re
import time

import pandas as pd
import requests

KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge_base"
CLASSES_FILE = KNOWLEDGE_DIR / "classes.csv"

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "plant-knowledge-base-builder/1.0"}

# we keep only the sections that can answer questions about a flower
# a section is kept if its title contains one of these words
USEFUL_SECTIONS = [
    "description", "characteristic", "botany", "etymology", "name", "naming",
    "distribution", "habitat", "range", "ecology", "cultivation", "garden",
    "use", "medicin", "toxic", "symbol", "cultur",
]
SKIPPED_SECTIONS = ["Psychoactive use"]

# long sections are cut, so a few famous flowers do not fill the whole index
MAX_WORDS = 250


# name of the document of a class, e.g. "colt's foot" -> colts_foot.md
def get_file_name(class_name):
    name = class_name.replace("'", "")
    name = re.sub(r"[^a-z]+", "_", name)
    return name.strip("_") + ".md"


# download the text of one Wikipedia page
def download_page(title):
    params = {
        "action": "query",
        "titles": title,
        "prop": "extracts|info",
        "explaintext": 1,           # plain text, without HTML
        "inprop": "url",
        "redirects": 1,
        "format": "json",
        "formatversion": 2,
    }
    response = requests.get(WIKIPEDIA_API, params=params, headers=HEADERS, timeout=30)

    # 429 = too many requests, Wikipedia says how many seconds to wait
    while response.status_code == 429:
        time.sleep(int(response.headers.get("Retry-After", 30)))
        response = requests.get(WIKIPEDIA_API, params=params, headers=HEADERS, timeout=30)

    response.raise_for_status()
    return response.json()["query"]["pages"][0]


# remove what is not a normal sentence
def clean_text(text):
    # parentheses left empty, or with only the pronunciation
    text = re.sub(r"\s*\((\s[^)]*)?\)", "", text)
    text = re.sub(r" +", " ", text).replace(" ,", ",")

    # titles of the subsections and items of the lists do not end with a full stop
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line.endswith((".", ".\"", ".)"))]
    return "\n".join(lines)


# keep the first sentences, up to MAX_WORDS words
def shorten(text):
    kept = []
    n_words = 0
    for sentence in re.split(r"(?<=\.)\s", text):
        n_words += len(sentence.split())
        if kept and n_words > MAX_WORDS:
            break
        kept.append(sentence)
    return " ".join(kept)


# split the page in sections: list of (title, text)
def get_sections(page_text):
    # titles are written like this: == Description ==
    parts = re.split(r"^== ([^=]+) ==$", page_text, flags=re.MULTILINE)

    # the first part has no title, it is the introduction
    sections = [("Overview", parts[0])]
    for title, text in zip(parts[1::2], parts[2::2]):
        is_useful = any(word in title.lower() for word in USEFUL_SECTIONS)
        if is_useful and title not in SKIPPED_SECTIONS:
            sections.append((title, text))

    sections = [(title, shorten(clean_text(text))) for title, text in sections]
    return [(title, text) for title, text in sections if text]


# write one document in markdown
def write_document(class_name, page):
    lines = [
        f"# {class_name}",
        "",
        f"Source: {page['fullurl']}",
        f"License: CC BY-SA 4.0, text from Wikipedia (revision {page['lastrevid']}), shortened",
    ]
    for title, text in get_sections(page["extract"]):
        lines += ["", f"## {title}", "", text]

    file = KNOWLEDGE_DIR / get_file_name(class_name)
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    classes = pd.read_csv(CLASSES_FILE)
    for class_name, title in zip(classes["class_name"], classes["wikipedia_page"]):
        if (KNOWLEDGE_DIR / get_file_name(class_name)).exists():
            continue
        page = download_page(title)
        write_document(class_name, page)
        print(class_name, "<-", page["title"])
        time.sleep(1)
