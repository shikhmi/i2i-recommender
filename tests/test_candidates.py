"""Проверки на искусственных данных. Доступ к исходным Parquet не нужен."""
import json
import math
from pathlib import Path
import tempfile
import unittest
import duckdb

from src.eda import DAY, checksum
from src.verify import verify_predictions
from src.evaluate import make_labels
from src.metrics import ndcg_at_k, recall_at_k
from src.rank_features import KNN_FEATURES, batches
from src.retrieval import allowed, build, prepare, sources, fuse, contributions
from src.submission import read_answer, predict, check


class TestMetrics(unittest.TestCase):
    def test_order(self):
        self.assertEqual(ndcg_at_k({2}, [2, 3]), 1)
        self.assertAlmostEqual(ndcg_at_k({2}, [3, 2]), 1 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k({2, 5}, [2]), 1 / (1 + 1 / math.log2(3)))

    def test_cutoff(self):
        self.assertEqual(ndcg_at_k({11}, list(range(1, 12))), 0)
        self.assertEqual(recall_at_k({100, 101}, list(range(1, 102))), .5)
        self.assertEqual(recall_at_k({1}, []), 0)
        self.assertEqual(ndcg_at_k(set(), [1]), 0)
        with self.assertRaises(ValueError):
            recall_at_k({1}, [1, 1])

    def test_fusion(self):
        pools = dict(region=[8, 7], local=[7], history=[], vv=[], vm=[])
        self.assertEqual(fuse(pools, contributions("equal")), [7, 8])
        self.assertEqual(allowed([-1, 2, 3], {2}, 2), [-1, 3])

    def test_invalid_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv"
            path.write_text("request_id,item_ids\nr1,-7 -7\n")
            with self.assertRaises(ValueError):
                list(read_answer(path))


def fixture(extra_future=False):
    db = duckdb.connect()
    db.execute("SET VARIABLE day_us = ?", [DAY])
    db.execute("""
        CREATE TABLE catalog(item_id INT, microcat_id INT, region_id INT, location_id INT);
        INSERT INTO catalog VALUES (-1,1,7,4),(2,1,7,4),(3,1,7,5),(4,1,7,5),
                                   (5,2,7,4),(6,1,8,9),(7,1,NULL,4),(8,1,7,4),(10,1,7,4);
        CREATE TABLE history(user_id INT, item_id INT, event_type VARCHAR,
                             event_time_offset_us BIGINT);
        CREATE TABLE requests(request_id VARCHAR, user_id INT, anchor_item_id INT,
                              anchor_view_offset_us BIGINT);
        INSERT INTO requests VALUES ('q1',1,3,-1),('empty',2,5,-1);
        CREATE TABLE requests_extra AS FROM requests
    """)
    events = [
        (1, -1, 'view', -300), (1, -1, 'favorite', -200),
        (1, 4, 'first_text_message', -250),
        (1, 2, 'view', -1), (1, 3, 'view', -1),
        (2, 3, 'view', -100), (2, 8, 'view', -80),
        (2, 8, 'first_text_message', -60),
        (1, 8, 'first_text_message', 0), (1, 8, 'first_text_message', 1),
        (1, -1, 'first_text_message', DAY - 1),
        (1, 2, 'first_text_message', DAY),
        (1, 3, 'first_text_message', 0), (1, 4, 'first_text_message', 0),
        (1, 5, 'first_text_message', 0), (1, 6, 'first_text_message', 0),
        (1, 7, 'first_text_message', 0)]
    if extra_future:
        events += [(1, 2, 'first_text_message', 777), (1, 8, 'favorite', 150)]
    db.executemany("INSERT INTO history VALUES (?,?,?,?)",
                   [(u, i, kind, t - 3*DAY) for u, i, kind, t in events])
    return db


class TestUserKNN(unittest.TestCase):
    def test_neighbors_and_exclusions(self):
        with fixture() as db:
            # У соседа есть уже запрещённый товар 4, старый контакт 10,
            # другая категория, другой регион и объект без региона.
            db.executemany("INSERT INTO history VALUES (2, ?, 'favorite', ?)",
                           [(item, -3 * DAY - 1) for item in (4, 10, 5, 6, 7)])
            db.execute("INSERT INTO history VALUES (1, 10, 'first_text_message', ?)", [-11 * DAY])
            prepare(db, 26)
            build(db)
            pools = dict(sources(db))["d26_1_3"]
            # Собственные просмотры -1 и 2 не дают голосов за самого себя.
            self.assertEqual(pools["knn"], [8])

    def test_neighbor_features_by_hand(self):
        with fixture() as db:
            cut = -3 * DAY
            # У покупателей 2 и 3 совпадает только якорь с пользователем 1.
            # Оба видели 8, только второй написал по нему до границы.
            db.executemany("INSERT INTO history VALUES (3, ?, ?, ?)", [
                (3, "view", cut - 10), (8, "view", cut - 5), (8, "favorite", cut - 2),
                (8, "first_text_message", cut), (8, "first_text_message", cut + 1),
            ])
            prepare(db, 26)
            build(db)
            make_labels(db)
            batch, = batches(db, evaluation=True, recipe="personal_knn")
            old, = batches(db, evaluation=True, recipe="personal_knn", knn_features=False)
        self.assertEqual(batch.qids, ["d26_1_3"])
        self.assertEqual(len(batch.x.columns), 28)
        base_features = batch.x.drop(columns=list(KNN_FEATURES))
        self.assertTrue(base_features.equals(old.x))
        self.assertEqual(batch.items.tolist(), old.items.tolist())
        x = batch.x.set_index(batch.items)
        self.assertEqual(x.loc[8, "rank_knn"], 1)
        self.assertEqual(x.loc[8, "knn_buyers"], 2)
        self.assertEqual(x.loc[8, "knn_writers"], 1)
        affinity = round(2e6 / math.sqrt(13)) / math.sqrt(12)
        votes = sum(round(1000 * affinity * w * 2 ** (-age / (3 * DAY)))
                    for w, age in [(3, 60), (2, 2)])
        self.assertAlmostEqual(x.loc[8, "knn_max_affinity"], affinity / 1e6, places=6)
        self.assertAlmostEqual(x.loc[8, "knn_score"], votes / 1e9, places=6)
        self.assertEqual(x.loc[2, list(KNN_FEATURES)].tolist(), [101, 0, 0, 0, 0])

    def test_batching_and_labels(self):
        with fixture() as db:
            prepare(db, 26)
            build(db)
            single = dict(sources(db, knn_batch_size=1))
            self.assertGreater(len(single), 1)
            self.assertEqual(single, dict(sources(db, knn_batch_size=50)))
            make_labels(db)
            labeled = dict(sources(db, evaluation=True))
            self.assertEqual(set(labeled), {"d26_1_3"})
            self.assertEqual(labeled["d26_1_3"]["knn"], [8])
            for name, ids in single["d26_1_3"].items():
                self.assertEqual(ids, labeled["d26_1_3"][name])
            old = dict(sources(db, include_knn=False))
            for qid, pools in single.items():
                self.assertEqual(old[qid], {k: v for k, v in pools.items() if k != "knn"})

    def test_ties_and_time_window(self):
        with fixture() as db:
            db.executemany("INSERT INTO history VALUES (2, ?, 'view', ?)",
                           [(10, -10 * DAY), (-1, -10 * DAY), (2, -10 * DAY - 1)])
            prepare(db, 26)
            build(db)
            ids = dict(sources(db))["d26_1_3"]["knn"]
            self.assertEqual(ids, [8, -1, 10])

    def test_fallback_and_weight(self):
        pools = dict(region=[5], local=[], vv=[], vm=[], history=[], knn=[])
        old, new = contributions("personal"), contributions("personal_knn")
        self.assertAlmostEqual(new["knn"][0], 2.4 / 5)
        self.assertEqual(fuse(pools, old), fuse(pools, new))
        pools["knn"] = [8, 5]
        self.assertEqual(fuse(pools, new), [8, 5])
        self.assertEqual(fuse(pools, old), [5])


class TestPipeline(unittest.TestCase):
    def test_future_changes_only_labels(self):
        predictions = []
        for future in (False, True):
            with fixture(future) as db:
                prepare(db, 26)
                build(db)
                before = dict(sources(db))
                self.assertEqual(db.sql("SELECT anchor FROM queries WHERE user_id=1").fetchone(), (3,))
                pools = before['d26_1_3']
                self.assertIn(8, pools['vm'])
                self.assertIn(-1, pools['history'])
                self.assertEqual(set(pools['region']), {-1, 2, 8, 10})
                make_labels(db)
                actual = dict(db.sql('FROM labels').fetchall())
                self.assertEqual(actual['d26_1_3'], [-1, 2, 8] if future else [-1, 8])
                predictions.append(before)
        self.assertEqual(*predictions)

    def test_predictions_against_independent_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            files = {}
            for name in ("answer.csv", "answer_extra.csv"):
                (out / name).write_text("request_id,item_ids\nq1,1 2\n")
                files[name] = {"sha256": checksum(out / name)}
            reference = out / "submission.json"
            reference.write_text(json.dumps({"files": files}))
            verify_predictions(out, reference)
            (out / "answer_extra.csv").write_text("request_id,item_ids\nq1,2 1\n")
            with self.assertRaisesRegex(SystemExit, "answer_extra.csv"):
                verify_predictions(out, reference)

    def test_mismatched_input_requests(self):
        with fixture() as db, tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            prepare(db, 29)
            build(db)
            predict(db, out, "weighted")
            db.execute("UPDATE requests SET user_id = 42 WHERE request_id = 'q1'")
            with self.assertRaisesRegex(ValueError, "не согласованы"):
                check(db, out)
            db.execute("INSERT INTO requests_extra SELECT * FROM requests_extra LIMIT 1")
            with self.assertRaisesRegex(ValueError, "Дубликат"):
                check(db, out)

    def test_final_files(self):
        with fixture() as db, tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            prepare(db, 29)
            build(db)
            predict(db, out, 'weighted')
            check(db, out)
            self.assertEqual(dict(read_answer(out / 'answer.csv'))['empty'], '')
            for name in ['answer.csv','answer_extra.csv']:
                (out / name).write_text('request_id,item_ids\nempty,\nq1,3\n')
            with self.assertRaises(ValueError):
                check(db, out)
