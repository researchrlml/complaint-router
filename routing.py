import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from urllib.request import urlopen
from zipfile import ZipFile

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_FILES = ("model.safetensors", "config.json", "tokenizer.json", "routing.json")
EXTRA_MODEL_FILES = (
    "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "baseline.json"
)


@dataclass(frozen=True)
class Prediction:
    category: str
    score: float
    threshold: float | None

    @property
    def needs_review(self):
        return self.threshold is None or self.score < self.threshold


def encode_complaints(texts, tokenizer, max_length):
    token_lists = tokenizer(
        texts, add_special_tokens=False, return_attention_mask=False, verbose=False
    )["input_ids"]
    budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    head = (budget - 1) * 2 // 3
    tail = budget - 1 - head

    encoded = []
    for token_ids in token_lists:
        if len(token_ids) > budget:
            token_ids = token_ids[:head] + [tokenizer.sep_token_id] + token_ids[-tail:]
        input_ids = tokenizer.build_inputs_with_special_tokens(token_ids)
        encoded.append({"input_ids": input_ids, "attention_mask": [1] * len(input_ids)})
    return encoded


def missing_model_files(folder):
    return [name for name in MODEL_FILES if not (folder / name).is_file()]


def download_model_archive(url, checksum, folder):
    archive_path = folder / "model-export.zip"
    with urlopen(url, timeout=60) as response, archive_path.open("wb") as file:
        shutil.copyfileobj(response, file, length=1024 * 1024)
    if checksum:
        with archive_path.open("rb") as file:
            actual_checksum = hashlib.file_digest(file, "sha256").hexdigest()
        if actual_checksum != checksum.lower():
            raise ValueError("The downloaded model archive has an unexpected checksum.")

    with ZipFile(archive_path) as archive:
        members = set(archive.namelist())
        for name in (*MODEL_FILES, *EXTRA_MODEL_FILES):
            member = f"distilbert/{name}"
            if member in members:
                with archive.open(member) as source, (folder / name).open("wb") as file:
                    shutil.copyfileobj(source, file, length=1024 * 1024)
    archive_path.unlink()


def load_distilbert(folder):
    missing = missing_model_files(folder)
    if missing:
        raise FileNotFoundError(f"The DistilBERT export is missing {', '.join(missing)}.")

    policy = json.loads((folder / "routing.json").read_text())
    if policy.get("text_encoding") != "head_tail":
        raise ValueError("Use the export from the final head-and-tail notebook.")

    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, use_safetensors=True
    ).to("cpu").eval()
    return tokenizer, model, policy


def predict_distilbert(text, tokenizer, model, policy):
    encoded = encode_complaints([text], tokenizer, policy["max_length"])[0]
    inputs = {key: torch.tensor([values], dtype=torch.long) for key, values in encoded.items()}
    with torch.inference_mode():
        scores = model(**inputs).logits.softmax(dim=-1)[0]
    confidence, index = scores.max(dim=0)
    label = model.config.id2label[index.item()]
    return Prediction(policy["class_titles"][label], confidence.item(), policy["threshold"])


def load_baseline(folder):
    artifact = json.loads((folder / "baseline.json").read_text())
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), vocabulary=artifact["vocabulary"])
    vectorizer.idf_ = np.asarray(artifact["idf"], dtype=np.float64)
    coefficients = np.asarray(artifact["coefficients"], dtype=np.float64)
    intercept = np.asarray(artifact["intercept"], dtype=np.float64)
    return vectorizer, coefficients, intercept, artifact["class_titles"], artifact["threshold"]


def predict_baseline(text, vectorizer, coefficients, intercept, class_titles, threshold):
    features = vectorizer.transform([text])
    scores = softmax((features @ coefficients.T + intercept)[0])
    index = int(scores.argmax())
    return Prediction(class_titles[index], float(scores[index]), threshold)
