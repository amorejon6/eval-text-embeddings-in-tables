import traceback
from pathlib import Path
from tqdm import tqdm
from experiments.shared.utils import get_model
from experiments.exp1_row_tests.common import load_table, cache_path, save_cache, source_hash, embed


def extract_base_embeddings(args, dataset, files, models):
    for name in models:
        model, tokenizer, dimensions = get_model(name)
        for file in tqdm(files, desc=f'{name}: base'):
            path = Path(args.input) / file
            try:
                df = load_table(path)
                vector = embed(model, tokenizer, dimensions, name, df)
                save_cache(cache_path(args, name, dataset, 'base', file), {
                    'vector': vector, 'source_hash': source_hash(path),
                    'shape': df.shape, 'max_seq_length': getattr(model, 'max_seq_length', None),
                })
            except Exception:
                traceback.print_exc()
                raise RuntimeError(f'Base extraction failed: {file}')
