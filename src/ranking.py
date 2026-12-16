"""Обучение и проверка ранжировщика, прогноз для запросов из Parquet."""

import argparse
import csv
import json
import platform
import tempfile
from pathlib import Path
from time import perf_counter

import catboost
import duckdb
import numpy as np
import pandas as pd

from .eda import FILES, ROOT, checksum, data_path
from .metrics import ndcg_at_k
from .pipeline import session
from .rank_audit import audit, check_catalog, recompute
from .rank_comparison import paired_change, per_request
from .rank_features import batches
from .ranker import (
    PARAMS,
    TRAIN_DAYS,
    TREE_COUNTS,
    evaluate,
    examples,
    fit,
    model_fold,
    read_fold,
    rerank,
    score,
    select,
    training_rows,
)
from .retrieval import DEFAULT_RECIPE, RECIPES, build, prepare
from .submission import check, predict

DEFAULT_OUT = ROOT / ".cache" / "ranking"
ANSWERS = ("answer.csv", "answer_extra.csv")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def input_hashes(folder):
    return {f"{name}.parquet": checksum(folder / f"{name}.parquet") for name in FILES}


def verify_baseline(row, hashes):
    """Сверка с сохранёнными метриками отбора на исходных данных."""
    reference = ROOT / "reference.json"
    if not reference.exists() or hashes != read_json(reference)["source_sha256"]:
        print("Другой набор данных. Сверка с эталоном дня 26 пропущена.")
        return
    actual = (
        row["requests"],
        row["nonempty"],
        row["pairs"],
        round(row["recall100"], 6),
        round(row["ndcg10"], 6),
    )
    metrics = {"personal": (0.342034, 0.149019), "personal_knn": (0.399086, 0.152387)}
    expected = (517374, 8356, 14150, *metrics[row["method"]])
    if actual != expected:
        raise ValueError(f"Изменились контрольные метрики RRF. Получено {actual}, ожидалось {expected}")
    print("Контрольные метрики RRF совпали.")


def save_importance(model, path):
    values = model.get_feature_importance(type="PredictionValuesChange", thread_count=1)
    importance = pd.DataFrame({"feature": model.feature_names_, "importance": values})
    importance.sort_values("importance", ascending=False).to_csv(path, index=False)


def train(args, out):
    recipe = args.recipe or DEFAULT_RECIPE
    # Для старого рецепта воспроизводим первоначальную сетку. Оба варианта
    # нового рецепта обучаем на одних и тех же группах и сравниваем в тех же точках.
    use_knn = recipe == "personal_knn"
    counts = (*TREE_COUNTS, 220) if use_knn else TREE_COUNTS
    hashes = input_hashes(args.data)
    parts = []
    for day in TRAIN_DAYS:
        with session(args) as db:
            part = training_rows(read_fold(db, day, recipe))
            parts.append(part)
            print(f"  Обучающих групп {part.stats['train_groups']}, строк {len(part.y)}", flush=True)
    pd.DataFrame([part.stats for part in parts]).to_csv(out / "training.csv", index=False)
    models = {}
    for variant in (["base", "knn"] if use_knn else ["base"]):
        print("Обучение CatBoostRanker на CPU, признаки", variant, flush=True)
        models[variant] = fit(parts, knn_features=variant == "knn", iterations=max(counts))
    del parts, part
    with session(args) as db:
        fold = read_fold(db, 26, recipe)
    trials = {}
    for variant, model in models.items():
        print("Проверка признаков", variant, flush=True)
        sample = model_fold(fold, model)
        trials[variant] = evaluate(sample, model, counts)
        verify_baseline(trials[variant][0], hashes)
        model.save_model(str(out / f"full_{variant}.cbm"))
        save_importance(model, out / f"importance_{variant}.csv")
    comparison = [dict(features="rrf", **trials["base"][0])]
    for variant, results in trials.items():
        comparison.extend(dict(features=variant, **row) for row in results[1:])
    pd.DataFrame(comparison).to_csv(out / "comparison_26.csv", index=False)
    # При равенстве NDCG и длины модели остаётся первый вариант с 23 признаками.
    best_cb = select(comparison[1:])
    variant = best_cb["features"]
    rows = trials[variant]
    chosen = select(rows)
    model = models[variant]
    fold = model_fold(fold, model)
    model.shrink(best_cb["trees"])
    model.save_model(str(out / "ranker.cbm"))
    pd.DataFrame(rows).to_csv(out / "metrics_26.csv", index=False)
    examples(fold, model).to_csv(out / "examples_26.csv", index=False)
    save_importance(model, out / "importance.csv")
    plan = {
        "recipe": recipe,
        "weights": RECIPES[recipe],
        "method": chosen["method"],
        "trees": chosen["trees"],
        "delta": chosen["delta"],
        "train_days": TRAIN_DAYS,
        "validation_day": 26,
        "params": {**PARAMS, "iterations": max(counts)},
        "feature_set": variant,
        "trial_sha256": {key: checksum(out / f"full_{key}.cbm") for key in models},
        "tested_trees": counts,
        "best_catboost_trees": best_cb["trees"],
        "features": model.feature_names_,
        "source_sha256": hashes,
        "model_sha256": checksum(out / "ranker.cbm"),
        "versions": {
            "python": platform.python_version(),
            "catboost": catboost.__version__,
            "duckdb": duckdb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    write_json(out / "selection.json", plan)
    print(f"Признаки {variant}, число признаков {len(model.feature_names_)}")
    print(f"Выбран {chosen['method']}, деревьев {chosen['trees']}, Δ {chosen['delta']:+.6f}")


def load_choice(args):
    path = args.out / "selection.json"
    if not path.exists():
        raise FileNotFoundError("Нет selection.json. Для обучения используется train с тем же --out")
    plan = read_json(path)
    if plan["source_sha256"] != input_hashes(args.data):
        raise ValueError("Исходные Parquet изменились после обучения")
    # Старые selection.json создавались до добавления UserKNN.
    plan.setdefault("recipe", "personal")
    k, weights = RECIPES[plan["recipe"]]
    if "weights" in plan and plan["weights"] != [k, list(weights)]:
        raise ValueError("После обучения изменились веса RRF")
    if plan["method"] == plan["recipe"]:
        return plan, None
    path = args.out / "ranker.cbm"
    if checksum(path) != plan["model_sha256"]:
        raise ValueError("Файл модели изменился после обучения")
    model = catboost.CatBoostRanker()
    model.load_model(str(path))
    if model.feature_names_ != plan["features"]:
        raise ValueError("Схема признаков модели отличается от selection.json")
    if getattr(args, "recipe", None) == "personal" and needs_knn(model):
        raise ValueError("Модели с 28 признаками нужен UserKNN. Для personal требуется модель из .cache/ranking-personal")
    if model.tree_count_ != plan["trees"]:
        raise ValueError("Не совпало количество деревьев")
    return plan, model


def needs_knn(model):
    return model is not None and "rank_knn" in model.feature_names_


def validate(args):
    """Оценить замену источников на дне 26 с зафиксированной моделью."""
    plan, model = load_choice(args)
    recipe = args.recipe or DEFAULT_RECIPE
    with session(args) as db:
        fold = read_fold(db, 26, recipe, knn_features=needs_knn(model))
        checked = check_catalog(db, fold.batch)
    rows = evaluate(fold, model, (plan["trees"],) if model is not None else ())
    verify_baseline(rows[0], plan["source_sha256"])
    report = {
        "recipe": recipe,
        "weights": RECIPES[recipe],
        "training_recipe": plan["recipe"],
        "model_sha256": plan["model_sha256"] if model is not None else None,
        "candidate_rows_checked": checked,
        "rows": rows,
    }
    if model is not None:
        independent, changes = recompute(fold, model)
        values = [rows[0]["recall100"], rows[0]["ndcg10"], rows[-1]["ndcg10"], rows[0]["oracle_ndcg10"]]
        if not np.allclose(values, independent, atol=1e-10, rtol=0) or rows[0]["misses"] != changes["no_hit"]:
            raise ValueError("Независимый пересчёт метрик не совпал")
        report["queries_by_ndcg_change"] = changes
    path = args.out / f"validation_{recipe}_26.json"
    write_json(path, report)
    print(f"Проверено {checked} пар. Отчёт сохранён в {path}")


def holdout(args):
    """Один независимый срез. Оцениваем только сохранённую модель и порядок RRF."""
    plan, model = load_choice(args)
    if plan["train_days"] != list(TRAIN_DAYS) or plan["validation_day"] != 26:
        raise ValueError("Дни обучения или подбора отличаются от зафиксированных")
    recipe = args.recipe or plan["recipe"]
    with session(args) as db:
        fold = read_fold(db, 28, recipe, knn_features=needs_knn(model))
        checked = check_catalog(db, fold.batch)
        buyers = dict(db.sql("SELECT request_id, user_id FROM rank_queries").fetchall())
        users = np.asarray([buyers[q] for q in fold.batch.qids])
    counts = (plan["trees"],) if model is not None else ()
    rows = evaluate(fold, model, counts)
    report = dict(day=28, recipe=recipe, train_days=plan["train_days"],
                  validation_day=plan["validation_day"], method=plan["method"],
                  candidate_rows_checked=checked, buyers=len(set(users)), rows=rows,
                  selection_sha256=checksum(args.out / "selection.json"))
    if model is not None:
        # Независимый расчёт по позициям попаданий на том же срезе.
        independent, changes = recompute(fold, model)
        values = [rows[0]["recall100"], rows[0]["ndcg10"], rows[-1]["ndcg10"], rows[0]["oracle_ndcg10"]]
        if not np.allclose(values, independent, atol=1e-10, rtol=0) or rows[0]["misses"] != changes["no_hit"]:
            raise ValueError("Не совпал независимый пересчёт метрик дня 28")
        # Повторные запросы одного покупателя остаются вместе при бутстрепе.
        before = np.asarray([ndcg_at_k(fold.truth[q], fold.batch.items[g][:10].tolist())
                             for q, g in fold.batch.groups()])
        after = per_request(fold, model, plan["trees"])
        paired = paired_change(before, after, users, repeats=2000, seed=42)
        if abs(paired["delta"] - rows[-1]["delta"]) > 1e-10:
            raise ValueError("Разность парных оценок не совпала с разностью средних")
        report.update(model_sha256=plan["model_sha256"], feature_count=len(model.feature_names_),
                      queries_by_ndcg_change=changes, paired=dict(repeats=2000, seed=42, **paired))
    write_json(args.out / "audit_28.json", report)
    pd.DataFrame(rows).to_csv(args.out / "metrics_28.csv", index=False)
    print(f"Проверено {checked} пар, отчёт сохранён в {args.out}")


def predict_ranked(db, out, model, recipe):
    primary = {row[0] for row in db.sql("SELECT request_id FROM requests").fetchall()}
    results = {}
    for i, batch in enumerate(batches(db, recipe=recipe, knn_features=needs_knn(model)), start=1):
        scores = score(batch, model)
        for qid, group in batch.groups():
            ids = rerank(batch.items[group], scores[group])[:10]
            results[qid] = " ".join(map(str, ids.tolist()))
        if i % 25 == 0:
            print(f"  Готово {len(results)} запросов", flush=True)
    for name, keys in zip(ANSWERS, (primary, results)):
        with (out / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
            for qid in sorted(keys):
                writer.writerow([qid, results[qid]])


def submit_files(args, stage):
    plan, model = load_choice(args)
    recipe = args.recipe or plan["recipe"]
    method = "catboost" if model is not None else recipe
    print("Прогноз на день 29", recipe, method, flush=True)
    with session(args) as db:
        prepare(db, 29)
        build(db)
        if model is None:
            predict(db, stage, recipe)
        else:
            predict_ranked(db, stage, model, recipe)
    with session(args) as db:
        check(db, stage)
    report = {
        "method": method,
        "recipe": recipe,
        "weights": RECIPES[recipe],
        "trees": plan["trees"],
        "selection_sha256": checksum(args.out / "selection.json"),
        "sha256": {name: checksum(stage / name) for name in ANSWERS},
    }
    write_json(stage / "run.json", report)
    print("SHA-256 answer.csv", report["sha256"]["answer.csv"])


def load_run(args):
    """Для check и replay-main проверяем ту же цепочку входов, что при прогнозе."""
    report = read_json(args.out / "run.json")
    if report["selection_sha256"] != checksum(args.out / "selection.json"):
        raise ValueError("После создания CSV изменился выбор модели. Требуется повторный predict")
    plan, model = load_choice(args)
    recipe = report["recipe"]
    if recipe not in RECIPES or (args.recipe and args.recipe != recipe):
        raise ValueError("Вариант кандидатогенерации не совпадает с run.json")
    k, weights = RECIPES[recipe]
    if report["weights"] != [k, list(weights)]:
        raise ValueError("После прогноза изменились веса RRF")
    expected = "catboost" if model is not None else recipe
    if report["method"] != expected or report["trees"] != plan["trees"]:
        raise ValueError("Параметры прогноза не совпадают с выбранной моделью")
    return report, model


def verify(args):
    report, _ = load_run(args)
    with session(args) as db:
        check(db, args.out)
    for name in ANSWERS:
        if checksum(args.out / name) != report["sha256"][name]:
            raise ValueError("Контрольная сумма не совпала для " + name)
    print("Контрольные суммы совпали")


def replay_main(args):
    """Пересчитать основной набор в отдельной сессии и сравнить готовый CSV побайтово."""
    report, model = load_run(args)
    recipe = report["recipe"]
    target = args.out / "answer.csv"
    if checksum(target) != report["sha256"][target.name]:
        raise ValueError("Исходный answer.csv не совпадает с run.json")
    with tempfile.TemporaryDirectory(dir=args.out) as tmp, session(args) as db:
        # Используем только основные запросы. История и каталог остаются полными.
        prepare(db, 29)
        db.execute("DELETE FROM queries WHERE request_id NOT IN (SELECT request_id FROM requests)")
        build(db)
        if model is None:
            predict(db, Path(tmp), recipe)
        else:
            predict_ranked(db, Path(tmp), model, recipe)
        if (Path(tmp) / target.name).read_bytes() != target.read_bytes():
            raise ValueError("Повторный прогноз не совпал с answer.csv")
    print("Повторный прогноз на основных запросах совпал побайтово", checksum(target))


def run(args):
    if getattr(args, "baseline", None) is not None and args.mode != "audit":
        raise ValueError("--baseline используется только при audit")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "validate":
        return validate(args)
    if args.mode == "audit":
        plan, _ = load_choice(args)
        report = audit(args, plan)
        write_json(args.out / "report_26.json", report)
        print("OK. Фильтры и пересчитанные метрики совпали.")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    if args.mode == "holdout":
        return holdout(args)
    if args.mode == "check":
        return verify(args)
    if args.mode == "replay-main":
        return replay_main(args)
    # Пишем файлы в рабочую папку только после успешного завершения этапа.
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        stage = Path(temp)
        if args.mode == "train":
            train(args, stage)
        else:
            submit_files(args, stage)
        for path in stage.iterdir():
            path.replace(args.out / path.name)
    print("Файлы сохранены в", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "validate", "audit", "holdout", "predict", "check", "replay-main"])
    parser.add_argument("--data", type=Path, default=data_path())
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--recipe", choices=["personal", "personal_knn"],
                        help="По умолчанию для train и validate используется personal_knn, "
                             "для holdout и predict берётся вариант из selection.json")
    parser.add_argument("--baseline", type=Path,
                        help="Для audit можно указать папку исходной модели на 140 деревьях")
    parser.add_argument("--threads", type=int,
                        help="Число потоков DuckDB. По умолчанию 1 для прогноза и проверки CSV, 2 для остальных режимов")
    parser.add_argument("--memory", default="5GB")
    start = perf_counter()
    args = parser.parse_args()
    if args.threads is None:
        # Для полного набора запросов ограничиваем пиковую нагрузку DuckDB.
        args.threads = 1 if args.mode in ("predict", "check", "replay-main") else 2
    run(args)
    print(f"Время {perf_counter() - start:.1f} с")
