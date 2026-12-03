import csv
import os
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from experiments.shared.models import get_model, MODEL_CONFIGS, MODELS

COLUMN_SEPARATOR = ' | '
ROW_SEPARATOR = ' || '
DELIMITERS = (',', ';', '\t')
ENCODINGS = ('utf-8-sig', 'cp1252', 'latin-1')

def detect_csv_format(filename):
    path = Path(filename)
    for encoding in ENCODINGS:
        # Validate the entire file, not just its initial sample.
        try:
            with path.open(encoding=encoding, newline='') as fp:
                while fp.read(65536):
                    pass
        except UnicodeDecodeError:
            continue
        scores = []
        for delimiter in DELIMITERS:
            widths = []
            try:
                with path.open(encoding=encoding, newline='') as fp:
                    for row in csv.reader(fp, delimiter=delimiter, strict=True):
                        if not row or not any(cell.strip() for cell in row):
                            continue
                        widths.append(len(row))
                        if len(widths) == 100:
                            break
            except csv.Error:
                continue
            if not widths:
                continue
            width, frequency = Counter(widths).most_common(1)[0]
            if width > 1:
                scores.append(((frequency / len(widths), int(widths[0] == width), width), delimiter))
        return (max(scores, key=lambda x: x[0])[1] if scores else ',', encoding)
    raise ValueError(f'Cannot decode CSV: {path}')


def find_delimiter(filename: str) -> str:
    return detect_csv_format(filename)[0]


def load_table(path, *, delimiter=None, encoding=None):
    if delimiter is None or encoding is None:
        detected_delimiter, detected_encoding = detect_csv_format(path)
        delimiter = detected_delimiter if delimiter is None else delimiter
        encoding = detected_encoding if encoding is None else encoding
    try:
        with open(path, encoding=encoding, newline='') as fp:
            reader = csv.reader(fp, delimiter=delimiter, strict=True)
            width = None
            for row in reader:
                if not row or (len(row) == 1 and not row[0].strip()):
                    continue
                if width is None:
                    width = len(row)
                elif len(row) != width:
                    raise ValueError(f'Inconsistent record width at line {reader.line_num}: expected {width}, got {len(row)}')
        df = pd.read_csv(path, sep=delimiter, encoding=encoding, dtype=str,
                         keep_default_na=False, na_values=[''], on_bad_lines='error')
    except (UnicodeError, csv.Error, ValueError, pd.errors.ParserError) as exc:
        raise ValueError(f'Error reading {path} (delimiter={delimiter!r}, encoding={encoding}): {exc}') from exc
    df = df.dropna(axis=1, how='all').dropna(how='all')
    if df.empty:
        raise ValueError(f'Empty table: {path}')
    return df


def load_clean_csv(file_path: str):
    return load_table(file_path)

def serialize_row(row):
    return COLUMN_SEPARATOR.join('' if pd.isna(value) else str(value).replace('|', '/') for value in row)

def serialize_rows(df):
    return [serialize_row(row) for row in df.itertuples(index=False, name=None)]

def serialize_table(df):
    return ROW_SEPARATOR.join(serialize_rows(df))

def serialize_header(df):
    return serialize_row(df.columns.tolist())

def _encode_text(model, text):
    return np.asarray(model.encode(text, show_progress_bar=False, normalize_embeddings=True, prompt=''), dtype=np.float32)

def content_embeddings(model, df, size, model_name, tokenizer=None, header=False, randow_row=False):
    import torch
    texts = [serialize_header(df)] if header else serialize_rows(df)
    if not texts:
        return np.empty((0, size), dtype=np.float32)
    batch_size = MODEL_CONFIGS[model_name].batch_size
    parts = []
    start = 0
    while start < len(texts):
        batch = texts[start:start + batch_size]
        try:
            with torch.inference_mode():
                vectors = model.encode(batch, batch_size=batch_size, normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=False, prompt='')
            vectors = np.asarray(vectors, dtype=np.float32)
            if vectors.shape != (len(batch), size) or not np.isfinite(vectors).all():
                raise ValueError('Invalid embedding batch')
            parts.append(vectors)
            start += len(batch)
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            torch.cuda.empty_cache()
            print(f'CUDA OOM. Reducing batch size to {batch_size}')
    return np.concatenate(parts, axis=0)

def load_embeddings(model_name, dataset, path, file_base):
    return joblib.load(os.path.join(path, f'{file_base}.pkl'))