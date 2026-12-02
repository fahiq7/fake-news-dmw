"""Train + evaluate all models and register results in the warehouse.

Examples (run from the backend/ folder):
    python -m scripts.train                                   # bundled sample data
    python -m scripts.train --data ../data/news.csv           # your own CSV
    python -m scripts.train --data ../data/raw                # folder with Fake.csv + True.csv
    python -m scripts.train --data ../data/WELFake.csv --invert-labels --max-rows 30000
"""
import argparse
import logging

from app.pipeline import train_and_register

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="CSV file or folder (default: auto-detect in ../data)")
    ap.add_argument("--invert-labels", action="store_true",
                    help="flip labels if your dataset uses 1=real / 0=fake (e.g. WELFake)")
    ap.add_argument("--max-rows", type=int, help="subsample for quick experiments")
    ap.add_argument("--test-size", type=float, default=0.2)
    a = ap.parse_args()

    results = train_and_register(a.data, a.invert_labels, a.max_rows, a.test_size)
    print(f"\nDataset: {results[0]['dataset']}  (train={results[0]['n_train']}, test={results[0]['n_test']})")
    print(f"{'model':<26}{'vectorizer':<8}{'acc':>7}{'prec':>7}{'rec':>7}{'f1':>7}")
    for r in results:
        m = r["metrics"]
        print(f"{r['model_label']:<26}{r['vectorizer']:<8}{m['accuracy']:>7.3f}{m['precision']:>7.3f}"
              f"{m['recall']:>7.3f}{m['f1']:>7.3f}")
    print("\nArtifacts saved to backend/artifacts/, metrics registered in the warehouse.")


if __name__ == "__main__":
    main()
