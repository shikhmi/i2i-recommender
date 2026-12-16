"""Проверка CatBoostClassifier на кандидатах personal_knn. День 28 не используется."""
import argparse
from pathlib import Path

from .classifier_data import check_baseline, check_cache, collect
from src.eda import ROOT, data_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "train", "audit", "all"))
    parser.add_argument("--data", type=Path, default=data_path())
    parser.add_argument("--out", type=Path, default=ROOT / ".cache" / "classifier")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory", default="5GB")
    args = parser.parse_args()
    if any((args.out / name).exists() for name in ("selection.json", "als_ranker.json", "fit.json")):
        parser.error("Укажи отдельную папку для классификатора через --out")
    args.out.mkdir(exist_ok=True, parents=True)
    plan = check_baseline(args)
    if args.mode in ("collect", "all"):
        collect(args, plan)
    if args.mode != "collect":
        from .classifier_eval import audit, train
        meta = check_cache(args.out, plan)
        if args.mode in ("all", "train"):
            train(args.out, meta)
        audit(args.out, meta)


if __name__ == "__main__":
    main()
