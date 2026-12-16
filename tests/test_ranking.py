"""Проверки ранжирования. Уменьшенный каталог и история создаются во временной папке."""

import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.eda import DAY, FILES
from src.evaluate import make_labels
from src.metrics import ndcg_at_k
from src.pipeline import session
from src.rank_comparison import checked_model, paired_change
from src.rank_features import Batch, batches, source_features
from src.ranker import Fold, evaluate, read_fold, rerank, select, training_rows
from src.ranking import load_choice, predict_ranked, read_json, run, write_json
from src.retrieval import build, contributions, fuse, prepare, sources
from src.submission import check, read_answer


def toy_files(folder):
    """В истории любимый товар -1. Пишут по товару 2, который посмотрели дважды."""
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE catalog AS
            SELECT i::INT AS item_id, 1 AS microcat_id, 7 AS region_id,
                   CASE WHEN i=2 THEN 5 ELSE 4 END AS location_id
            FROM range(-1,16) AS r(i);
            INSERT INTO catalog VALUES (30,2,7,4),(31,1,8,4);
            CREATE TABLE history(user_id INT, item_id INT, event_type VARCHAR,
                                 event_time_offset_us BIGINT);
            CREATE TABLE requests(request_id VARCHAR, user_id INT, anchor_item_id INT,
                                  anchor_view_offset_us BIGINT);
            INSERT INTO requests VALUES ('q1',-29,3,-1000000);
            CREATE TABLE requests_extra AS FROM requests;
            INSERT INTO requests_extra VALUES ('empty',999,30,-1000000)
        """)
        events = []
        for day in (15, 18, 21, 24, 26, 28, 29):
            cut = (day - 29) * DAY
            for item, action, sec in [
                (-1, "favorite", -200),
                (2, "view", -100),
                (2, "view", -60),
                (4, "first_text_message", -30),
                (3, "view", -1),
            ]:
                events.append((-day, item, action, cut + sec * 1000000))
            if day < 29:
                events.append((-day, 2, "first_text_message", cut))
        events.append((999, 30, "view", -1000000))
        db.executemany("INSERT INTO history VALUES (?,?,?,?)", events)
        for name in FILES:
            db.table(name).write_parquet(str(folder / f"{name}.parquet"))


class TestRanking(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        self.args = Namespace(data=path, out=path / "out", memory="1GB", threads=2, recipe=None)
        toy_files(path)
        quiet = redirect_stdout(StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_future_changes_labels_only(self):
        with session(self.args) as db:
            before = read_fold(db, 26, "personal_knn")
        with session(self.args) as db:
            cut = -3 * DAY
            # История из Parquet доступна только для чтения.
            db.execute("CREATE TEMP TABLE changed AS SELECT * FROM history")
            db.executemany(
                "INSERT INTO changed VALUES (-26, 5, ?, ?)",
                [
                    ("favorite", cut),
                    ("first_text_message", cut + DAY - 1),
                    ("first_text_message", cut + DAY),
                ],
            )
            db.execute("INSERT INTO changed VALUES (-26, 6, 'first_text_message', ?)", [cut + DAY])
            db.execute("CREATE OR REPLACE TEMP VIEW history AS FROM changed")
            after = read_fold(db, 26, "personal_knn")
        self.assertEqual(list(before.truth.values()), [[2]])
        self.assertEqual(list(after.truth.values()), [[2, 5]])
        np.testing.assert_array_equal(before.batch.items, after.batch.items)
        pd.testing.assert_frame_equal(before.batch.x, after.batch.x)
        x = before.batch.x.set_index(before.batch.items)
        self.assertEqual(x.loc[2, "my_views"], 2)
        self.assertEqual(x.loc[-1, "my_favorites"], 1)
        self.assertEqual(x.loc[2, "touch_age_min"], 1)
        self.assertEqual(x.loc[2, "same_location"], 0)
        self.assertEqual(x.loc[5, "item_age_min"], -1)
        self.assertNotIn(4, x.index)

    def test_future_blind_inference_matches_labeled_batches(self):
        """Меняем состав размеченных запросов и сравниваем с инференсом без будущего."""
        def collect(day, labeled):
            cut = (day - 29) * DAY
            with session(self.args) as db:
                db.execute("CREATE TEMP TABLE events AS FROM history WHERE event_time_offset_us < ?", [cut])
                db.executemany("INSERT INTO events VALUES (777, ?, 'view', ?)", [(1, cut - 2), (3, cut - 1)])
                # Покупатель без целей участвует в соседстве и пропадает только из списка запросов.
                db.executemany("INSERT INTO events VALUES (778, ?, 'view', ?)", [(9, cut - 2), (3, cut - 1)])
                if labeled:
                    db.executemany("INSERT INTO events VALUES (?, ?, ?, ?)", [
                        (-day, 2, "first_text_message", cut),
                        (777, 1, "first_text_message", cut + DAY - 1),
                        (777, 2, "first_text_message", cut + DAY),
                        (777, 5, "favorite", cut),
                        (-day, 6, "view", cut),
                    ])
                db.execute("CREATE OR REPLACE TEMP VIEW history AS FROM events")
                prepare(db, day)
                build(db)
                if labeled:
                    make_labels(db)
                    self.assertEqual(dict(db.sql("FROM labels").fetchall()),
                                     {f"d{day}_{-day}_3": [2], f"d{day}_777_3": [1]})
                rows = {}
                for batch in batches(db, evaluation=labeled, batch_size=1 if labeled else 10,
                                     recipe="personal_knn"):
                    for qid, group in batch.groups():
                        frame = batch.x.iloc[group].reset_index(drop=True)
                        self.assertEqual(frame.shape[1], 28)
                        rows[qid] = frame.assign(item_id=batch.items[group])
                return rows

        for day in (15, 18, 21, 24, 26, 28):
            with self.subTest(day=day):
                past_only = collect(day, False)
                with_targets = collect(day, True)
                self.assertEqual(set(past_only), set(with_targets) | {f"d{day}_778_3"})
                for qid in with_targets:
                    pd.testing.assert_frame_equal(past_only[qid], with_targets[qid], check_exact=True)

    def test_knn_only_item_keeps_original_feature_meaning(self):
        pools = dict(region=[5], local=[], history=[], vv=[], vm=[], knn=[8])
        batch = source_features([("request", pools)], contributions("personal_knn"))
        self.assertEqual(batch.items.tolist(), [8, 5])
        self.assertEqual(batch.x.rrf_rank.tolist(), [1, 2])
        self.assertEqual(batch.x.sources.tolist(), [0, 1])
        self.assertNotIn("rank_knn", batch.x)
        self.assertTrue((batch.x.filter(regex="^rank_").iloc[0] == 101).all())

    def test_personal_and_batching(self):
        with session(self.args) as db:
            prepare(db, 29)
            build(db)
            expected = {qid: fuse(pool, contributions("personal")) for qid, pool in sources(db)}
            for size in (1, 128):
                actual = {
                    qid: b.items[g].tolist()
                    for b in batches(db, batch_size=size)
                    for qid, g in b.groups()
                }
                self.assertEqual(actual, expected)
                self.assertEqual(actual["empty"], [])

    def test_same_features_at_training_and_inference(self):
        with session(self.args) as db:
            db.execute("""CREATE TEMP TABLE history_plus AS
                SELECT * FROM history UNION ALL
                SELECT 111, 5, 'view', -3 * 86400000000 - 5000000""")
            db.execute("CREATE OR REPLACE TEMP VIEW history AS FROM history_plus")
            labeled = read_fold(db, 26, "personal_knn").batch
            full = list(batches(db, evaluation=False, batch_size=1, recipe="personal_knn"))
        self.assertEqual(len(full), 2)
        same = next(b for b in full if b.qids == labeled.qids)
        np.testing.assert_array_equal(same.items, labeled.items)
        pd.testing.assert_frame_equal(same.x, labeled.x)

    def test_paired_intervals_keep_users_together(self):
        before = np.array([0., 1., 0., 1.])
        after = np.array([1., 0., 0.5, 0.5])
        change = paired_change(before, after, [11, 11, 22, 22], repeats=100)
        self.assertEqual(change["ci95"], [0., 0.])
        self.assertEqual(change["improved"], change["worsened"])

    def test_ranked_prediction_with_all_features(self):
        args = self.args
        args.mode = "train"
        run(args)
        plan = read_json(args.out / "selection.json")
        model = checked_model(args.out / "full_knn.cbm", plan["trial_sha256"]["knn"])
        self.assertEqual(len(model.feature_names_), 28)
        table = pd.read_csv(args.out / "comparison_26.csv")
        self.assertEqual(len(table), 9)
        self.assertEqual(table.recall100.nunique(), 1)
        with session(args) as db:
            prepare(db, 29)
            build(db)
            predict_ranked(db, args.out, model, "personal_knn")
        with session(args) as db:
            check(db, args.out)
        answers = dict(read_answer(args.out / "answer_extra.csv"))
        self.assertEqual(answers["empty"], "")
        self.assertEqual(len(answers["q1"].split()), 10)
        (args.out / "full_knn.cbm").write_bytes(b"changed")
        args.mode = "audit"
        with self.assertRaisesRegex(ValueError, "full_knn"):
            run(args)

    def test_full_denominator_and_misses(self):
        b = Batch(
            ["a", "b", "c"], np.array([2, 1, 0]), np.array([1, 2, 3]), pd.DataFrame({"rank": [1, 2, 1]})
        )
        fold = Fold(26, 6, {"a": [2, 9], "b": [8], "c": [7]}, b)
        (row,) = evaluate(fold)
        self.assertEqual(row["misses"], 2)
        self.assertAlmostEqual(row["recall100"], 0.5 / 3)
        self.assertAlmostEqual(row["ndcg10"], ndcg_at_k([2, 9], [1, 2]) / 3)
        self.assertAlmostEqual(row["oracle_ndcg10"], ndcg_at_k([2, 9], [2]) / 3)
        self.assertAlmostEqual(row["ndcg10_all"], row["ndcg10"] / 2)
        _, y, counts, _, _ = training_rows(fold)
        self.assertEqual(y.tolist(), [0, 1])
        self.assertEqual(counts, [2])

    def test_ties_and_fallback(self):
        ordered = rerank(np.array([9, 2, -3]), np.array([1.0, 1.0, 3.0]))
        self.assertEqual(ordered.tolist(), [-3, 9, 2])
        baseline = {"ndcg10": 0.25, "trees": 0}
        self.assertEqual(select([{"ndcg10": 0.25, "trees": 80}, baseline]), baseline)
        self.assertEqual(select([{"ndcg10": 0.22, "trees": 80}, baseline]), baseline)

    def test_knn_fallback_when_rrf_already_perfect(self):
        args = self.args
        for mode in ("train", "validate", "audit", "holdout", "predict", "check", "replay-main"):
            args.mode = mode
            run(args)
        plan, model = load_choice(args)
        self.assertEqual(plan["recipe"], "personal_knn")
        self.assertEqual(plan["method"], "personal_knn")
        self.assertIsNone(model)
        self.assertEqual(read_json(args.out / "run.json")["method"], "personal_knn")
        rows = read_json(args.out / "validation_personal_knn_26.json")["rows"]
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["ndcg10"], 1)

    def test_train_holdout_predict_check(self):
        args = self.args
        args.recipe = "personal"
        for mode in ("train", "validate", "audit", "holdout", "predict", "check", "replay-main"):
            args.mode = mode
            run(args)
            if mode == "validate":
                report = read_json(args.out / "validation_personal_knn_26.json")
                self.assertEqual(report["training_recipe"], "personal")
                self.assertEqual(report["rows"][0]["method"], "personal_knn")
                self.assertEqual(report["candidate_rows_checked"], 15)
            if mode == "audit":
                report = read_json(args.out / "report_26.json")
                self.assertEqual(report["candidate_rows_checked"], 15)
                self.assertAlmostEqual(report["catboost_ndcg10"], 1)
                self.assertFalse((args.out / "metrics_28.csv").exists())
            if mode == "train":
                self.assertFalse((args.out / "metrics_28.csv").exists())
                plan, model = load_choice(args)
                self.assertEqual(plan["train_days"], [15, 18, 21, 24])
                self.assertIsNotNone(model)
                self.assertEqual(plan["recipe"], "personal")
                self.assertEqual(len(plan["features"]), 23)
                # Имитируем исходный формат файла выбора модели до появления UserKNN.
                del plan["recipe"], plan["weights"]
                write_json(args.out / "selection.json", plan)
                saved = (args.out / "selection.json").read_bytes()
                args.recipe = "personal_knn"
        holdout = read_json(args.out / "audit_28.json")
        self.assertEqual(holdout["day"], 28)
        self.assertEqual(holdout["candidate_rows_checked"], 15)
        self.assertAlmostEqual(holdout["paired"]["after"], holdout["rows"][-1]["ndcg10"])
        self.assertEqual(saved, (args.out / "selection.json").read_bytes())
        answers = dict(read_answer(args.out / "answer_extra.csv"))
        self.assertEqual(answers["empty"], "")
        self.assertEqual(len(answers["q1"].split()), 10)
        self.assertEqual(answers["q1"].split()[0], "2")
        self.assertEqual(read_json(args.out / "run.json")["method"], "catboost")
        self.assertEqual(read_json(args.out / "run.json")["recipe"], "personal_knn")
        args.mode = "check"
        data_file = args.data / "history.parquet"
        saved_history = data_file.read_bytes()
        data_file.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Parquet изменились"):
            run(args)
        data_file.write_bytes(saved_history)
        params = read_json(args.out / "run.json")
        params["weights"][0] += 1
        write_json(args.out / "run.json", params)
        with self.assertRaisesRegex(ValueError, "веса RRF"):
            run(args)
        params["weights"][0] -= 1
        write_json(args.out / "run.json", params)
        (args.out / "ranker.cbm").write_bytes(b"changed")
        for mode in ("check", "replay-main"):
            args.mode = mode
            with self.assertRaisesRegex(ValueError, "Файл модели изменился"):
                run(args)
