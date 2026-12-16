"""Сравнение источников кандидатов и прогноз без ранжирования CatBoost."""
import argparse
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from .eda import ROOT, connect, data_path, checksum
from .evaluate import evaluate
from .retrieval import prepare, build, RECIPES
from .submission import predict, check


@contextmanager
def session(args):
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        with connect(args.data, temp, args.memory, args.threads) as db:
            yield db


def run(args):
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    recipe = args.recipe
    if args.mode in ("all", "validate"):
        with session(args) as db:
            print(f"Валидация, день {args.day}", flush=True)
            prepare(db, args.day)
            build(db)
            best = evaluate(db, out, args.day)
            recipe = recipe or best
    if args.mode in ("all", "predict"):
        if not recipe:
            raise ValueError("Для predict требуется параметр --recipe")
        print(f"Прогноз: {recipe}", flush=True)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp)
            with session(args) as db:
                prepare(db, 29)
                build(db)
                predict(db, stage, recipe)
            with session(args) as db:
                check(db, stage)
            names = ["answer.csv", "answer_extra.csv"]
            report = {"recipe": recipe, "weights": RECIPES[recipe],
                      "sha256": {name: checksum(stage / name) for name in names}}
            for name in names:
                (stage / name).replace(out / name)
            (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report)
    if args.mode == "check":
        with session(args) as db:
            check(db, out)
        run_file = out / "run.json"
        if run_file.exists():
            for name in ("answer.csv", "answer_extra.csv"):
                if checksum(out / name) != json.loads(run_file.read_text())["sha256"][name]:
                    raise ValueError("Изменился " + name)
            print("Контрольные суммы совпали")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["all", "validate", "predict", "check"], nargs="?", default="all")
    parser.add_argument("--day", type=int, choices=(15, 18, 21, 24, 26), default=26)
    parser.add_argument("--recipe", choices=sorted(RECIPES))
    parser.add_argument("--data", type=Path, default=data_path())
    parser.add_argument("--out", type=Path, default=ROOT / "reports/candidates")
    parser.add_argument("--threads", type=int,
                        help="Число потоков DuckDB. По умолчанию 1 для прогноза и проверки CSV, 2 для остальных режимов")
    parser.add_argument("--memory", default="5GB")
    start = perf_counter()
    args = parser.parse_args()
    if args.threads is None:
        # Для полного набора запросов ограничиваем пиковую нагрузку DuckDB.
        args.threads = 1 if args.mode in ("all", "predict", "check") else 2
    run(args)
    print(f"Время: {perf_counter()-start:.1f} с")
