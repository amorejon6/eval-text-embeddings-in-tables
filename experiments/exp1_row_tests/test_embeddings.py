from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from experiments.shared.utils import get_model
from experiments.shared.abstract_words import load_vocabulary
from experiments.exp1_row_tests.common import load_table, cache_path, save_cache, source_hash, embed, similarity, rng_for

def transform(df, test, rng, vocabulary=None):
    if test == 'test1':
        return df.iloc[:, rng.permutation(df.shape[1])]
    if test == 'test2':
        deleted = rng.choice(df.shape[1], size=df.shape[1] // 2, replace=False)
        return df.iloc[:, ~np.isin(np.arange(df.shape[1]), deleted)]
    if test == 'test3':
        if vocabulary is None:
            raise ValueError("Test 3 requires the abstract vocabulary")
        return pd.DataFrame(rng.choice(vocabulary, size=df.shape, replace=True))
    if test == 'test4':
        return df
    raise ValueError(test)

def run_test(args, dataset, files, models, test):
    vocabulary, vocabulary_hash = load_vocabulary(args.abstract_words) if test == "test3" else (None, None)
    for name in models:
        model, tokenizer, dimensions = get_model(name)
        records = []
        for file in tqdm(files, desc=f'{name}: {test}'):
            path = Path(args.input) / file
            df = load_table(path)
            base = joblib.load(cache_path(args, name, dataset, 'base', file))
            if (base['source_hash'] != source_hash(path) or tuple(base['shape']) != df.shape
                    or base['max_seq_length'] != getattr(model, 'max_seq_length', None)):
                raise ValueError(f'Stale base cache: {file}; regenerate with -e yes')
            modified = transform(df, test, rng_for(args.seed, dataset, file, test), vocabulary)
            vector = embed(model, tokenizer, dimensions, name, modified, header=(test == 'test4'))
            score = similarity(base['vector'], vector)
            save_cache(cache_path(args, name, dataset, test, file), {
                'vector': vector, 'source_hash': base['source_hash'], 'seed': args.seed,
            })
            records.append({
                'file': file, 'n_rows': df.shape[0], 'n_cols': df.shape[1],
                'modified_n_rows': 1 if test == 'test4' else modified.shape[0],
                'modified_n_cols': modified.shape[1], 'cosine_similarity': score,
                'score': 1 - score if test == 'test3' else score,
                'seed': args.seed, 'vocabulary_sha256': vocabulary_hash, 
            })
        out = Path(args.result) / test / dataset
        out.mkdir(parents=True, exist_ok=True)
        detail = pd.DataFrame(records)
        detail.to_csv(out / f'{name}_{dataset}_per_table.csv', index=False)
        scores = detail['score']
        pd.DataFrame([{'Average': scores.mean(), 'Standard deviation': scores.std(ddof=0),
                       'n_tables': len(scores)}]).to_csv(out / f'{name}_{dataset}.csv', index=False)

def test_random_reording_embeddings(args, dataset, files, models):
    run_test(args, dataset, files, models, 'test1')

def test_random_deletion_of_columns(args, dataset, files, models):
    run_test(args, dataset, files, models, 'test2')

def test_random_string(args, dataset, files, models):
    run_test(args, dataset, files, models, 'test3')

def test_header_vector(args, dataset, files, models):
    run_test(args, dataset, files, models, 'test4')