import hashlib
from pathlib import Path
import os
import tempfile
import joblib
import numpy as np
import pandas as pd
from experiments.shared.utils import find_delimiter, content_embeddings

def load_table(path):
    delimiter = find_delimiter(str(path))

    try:
        df = pd.read_csv(path, sep=delimiter, dtype=str)

    except pd.errors.ParserError as e:
        raise ValueError(f"Error parsing CSV file: {path}\nDetected delimiter: {delimiter!r}\nOriginal error: {e}") from e

    df = df.dropna(axis=1, how="all").dropna(how="all")

    if df.empty:
        raise ValueError(f"Empty table: {path}")

    return df

def table_vector(embeddings):
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError('Expected a nonempty finite row embedding matrix')
    v = x.mean(axis=0)
    if not np.linalg.norm(v):
        raise ValueError('Zero table embedding')
    return v

def similarity(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 1 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Incompatible table vectors')
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        raise ValueError('Undefined cosine for zero vector')
    return float(np.clip(np.dot(a, b) / denominator, -1, 1))

def rng_for(seed, dataset, file, test):
    key = f'{seed}:{dataset}:{file}:{test}'.encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], 'big'))

def cache_path(args, model, dataset, variant, file):
    return Path(args.cache_dir) / model / dataset / variant / (file + '.pkl')

def save_cache(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    os.close(fd)
    try:
        joblib.dump(value, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def embed(model, tokenizer, dimensions, name, df, header=False):
    return table_vector(content_embeddings(model, df, dimensions, name, tokenizer, header=header))
