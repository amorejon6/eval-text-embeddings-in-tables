import csv
import os
import joblib
import numpy as np
import pandas as pd
import torch
import chardet
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from experiments.shared.models import get_model, MODEL_CONFIGS, MODELS

__all__ = [
    "random_words",
    "get_model",
    "find_delimiter",
    "load_clean_csv",
    "content_embeddings",
    "load_embeddings",
]

_CACHE_FOLDER = "models"

COLUMN_SEPARATOR = " | "
ROW_SEPARATOR = " || "

def serialize_row(row):
    return COLUMN_SEPARATOR.join(str(value).replace("|", "/") for value in row)

def serialize_rows(df):
    return [serialize_row(row) for row in df.itertuples(index=False, name=None)]

def serialize_table(df):
    return ROW_SEPARATOR.join(serialize_rows(df))

def serialize_header(df):
    return serialize_row(df.columns.tolist())

import csv
from collections import Counter


import csv
from collections import Counter


def find_delimiter(filename: str) -> str:
    candidates = [",", ";", "\t", "|"]
    encodings = ["utf-8-sig", "cp1252", "latin-1"]
    max_rows = 100

    for encoding in encodings:
        results = []

        try:
            for delimiter in candidates:
                column_counts = []

                try:
                    with open(filename, "r", encoding=encoding, newline="") as fp:
                        reader = csv.reader(fp, delimiter=delimiter, quotechar='"', strict=True)

                        for row in reader:
                            if not row or not any(cell.strip() for cell in row):
                                continue

                            column_counts.append(len(row))

                            if len(column_counts) >= max_rows:
                                break

                except csv.Error:
                    continue

                if not column_counts:
                    continue

                # Single-row CSV
                if len(column_counts) == 1:
                    num_columns = column_counts[0]
                    consistency = 1.0
                    header_matches = 1

                # Multi-row CSV
                else:
                    num_columns, frequency = Counter(column_counts).most_common(1)[0]

                    consistency = frequency / len(column_counts)

                    header_matches = int(column_counts[0] == num_columns)

                if num_columns > 1:
                    results.append({
                        "delimiter": delimiter,
                        "consistency": consistency,
                        "header_matches": header_matches,
                        "num_columns": num_columns
                    })

            # Single-column CSV or no detectable delimiter
            if not results:
                return ","

            best = max(
                results,
                key=lambda x: (x["consistency"], x["header_matches"], x["num_columns"])
            )

            return best["delimiter"]

        except UnicodeDecodeError:
            continue

    raise ValueError(f"Unable to read file: {filename}")

def load_clean_csv(file_path: str):
    with open(file_path, "rb") as f:
        result = chardet.detect(f.read(10000))
        encoding = result.get("encoding") or "utf-8"

    try:
        df = pd.read_csv(file_path, encoding=encoding, on_bad_lines="skip")
    except Exception:
        return None

    df.dropna(axis="columns", how="all", inplace=True)
    df.dropna(how="all", inplace=True)

    if df.empty:
        return None

    return df

def _encode_text(model, text):
    emb = model.encode(text, show_progress_bar=False, normalize_embeddings=True)
    emb = np.asarray(emb, dtype=np.float32)
    return emb

def content_embeddings(model, df, size, model_name, tokenizer=None, header=False, randow_row=False):
    if header:
        texts = [serialize_header(df)]
    else:
        texts = serialize_rows(df)

    if not texts:
        return np.empty((0, size), dtype=np.float32)

    batch_size = MODEL_CONFIGS[model_name].batch_size

    all_embeddings = []

    start = 0

    while start < len(texts):
        batch = texts[start:start + batch_size]

        try:
            with torch.inference_mode():
                embeddings = model.encode(batch, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, prompt="")

            all_embeddings.append(np.asarray(embeddings, dtype=np.float32))

            start += len(batch)

        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise

            batch_size = max(1, batch_size // 2)
            torch.cuda.empty_cache()

            print(f"CUDA OOM. Reducing batch size to {batch_size}")

    return np.concatenate(all_embeddings, axis=0)

def load_embeddings(model_name, dataset, path, file_base):
    file_path = os.path.join(path, f"{file_base}.pkl")
    with open(file_path, "rb") as f:
        return joblib.load(f)
