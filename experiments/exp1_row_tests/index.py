import argparse
from pathlib import Path
from experiments.shared.abstract_words import DEFAULT
from experiments.exp1_row_tests.extract_embeddings import extract_base_embeddings
from experiments.exp1_row_tests.test_embeddings import run_test
from experiments.shared.models import MODELS

TESTS = ['test1', 'test2', 'test3', 'test4']

def main():
    parser = argparse.ArgumentParser(description='Experiment 1: table-level intrinsic evaluation')
    parser.add_argument('-i', '--input', default='sensors', choices=['wikitables', 'dublin', 'sensors'])
    parser.add_argument('-m', '--model', default='all-mini', choices=['all'] + MODELS)
    parser.add_argument('-r', '--result', default='results/exp1')
    parser.add_argument('-t', '--test', default='test1', choices=['all'] + TESTS)
    parser.add_argument('-e', '--embeddings', default='yes', choices=['yes', 'no'])
    parser.add_argument('--datasets-dir', default='datasets_preprocessed')
    parser.add_argument('--cache-dir', default='cache_embeddings/exp1')
    parser.add_argument('--limit-files', type=int, default=0, help='0 = all CSV files')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--abstract-words', type=Path, default=DEFAULT)
    args = parser.parse_args()

    if args.limit_files < 0:
        parser.error('--limit-files must be nonnegative')

    dataset = args.input   
    args.input = str(Path(args.datasets_dir) / dataset)

    files = sorted(p.name for p in Path(args.input).iterdir() if p.is_file() and p.suffix.lower() == '.csv')

    if args.limit_files:
        files = files[:args.limit_files]
    if not files:
        parser.error('No CSV files found')
    models = MODELS if args.model == 'all' else [args.model]
    tests = TESTS if args.test == 'all' else [args.test]
    if args.embeddings == 'yes':
        extract_base_embeddings(args, dataset, files, models)
    for test in tests:
        run_test(args, dataset, files, models, test)

if __name__ == "__main__":
    main()