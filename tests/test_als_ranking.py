"""Признаки ALS для ранжирования. Все срезы здесь искусственные."""
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.als import ALS_FEATURES, candidate_features, score_requests, top_ids
from experiments.als_evaluate import evaluate_models, read_frame, validation
from experiments.als_ranking import collect_day, enrich, feature_inputs
from src.eda import DAY
from src.pipeline import session
from src.ranker import TrainingPart, fit, read_fold
from test_ranking import toy_files


class TestALSFeatures(unittest.TestCase):
    def test_scores_and_ranks_in_candidate_order(self):
        items = np.array([-7, 2, 4, 6])
        model = SimpleNamespace(item_factors=np.array([[3., 4.], [1., 0.], [0., 9.], [2., 0.]]),
                                user_factors=np.array([[0., 1.]]))
        _, user, item, banned = next(score_requests(np.array([1]), items, model,
                                                     [("q", 1, 2, [4])]))
        lists = [top_ids(items, v, banned) for v in (user, item)]
        features = candidate_features(np.array([6, 0, -7, 50]), items, user, item, lists)
        # 4 был бы первым по оценке покупателя, но он исключён до ранжирования.
        np.testing.assert_allclose(features, [[0, 1, 2, 1, 1], [0, 0, 101, 101, 0],
                                              [4, .6, 1, 2, 1], [0, 0, 101, 101, 0]])

    def test_known_item_outside_top100_keeps_scores(self):
        ids = np.arange(102)
        values = np.linspace(1., 0., 102)
        result = candidate_features(np.array([100, 999]), ids, values, -values, [ids[:100], ids[:100]])
        np.testing.assert_allclose(result[0], [values[100], -values[100], 101, 101, 1])
        np.testing.assert_array_equal(result[1], [0, 0, 101, 101, 0])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.args = Namespace(data=self.path, threads=1, memory="1GB")
        toy_files(self.path)
        quiet = redirect_stdout(StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_future_changes_only_labels(self):
        snapshots = []
        for changed in (False, True):
            with session(self.args) as db:
                if changed:
                    db.execute("""CREATE TEMP TABLE augmented AS SELECT * FROM history UNION ALL
                                  SELECT -26, 5, 'first_text_message', ? UNION ALL
                                  SELECT 98, 6, 'favorite', ?""", [-3 * DAY, -3 * DAY + 1])
                    db.execute("CREATE OR REPLACE TEMP VIEW history AS FROM augmented")
                fold = read_fold(db, 26, "personal_knn")
                original = fold.batch.x.copy()
                items = fold.batch.items.copy()
                rows, requests = feature_inputs(db)
            enrich(fold.batch, rows, requests)
            np.testing.assert_array_equal(items, fold.batch.items)
            pd.testing.assert_frame_equal(original, fold.batch.x.drop(columns=list(ALS_FEATURES)))
            snapshots.append(fold)
        self.assertNotEqual(snapshots[0].truth, snapshots[1].truth)
        np.testing.assert_array_equal(snapshots[0].batch.items, snapshots[1].batch.items)
        pd.testing.assert_frame_equal(snapshots[0].batch.x, snapshots[1].batch.x)

    def test_feature_validation_rejects_wrong_missing_values(self):
        columns = ["first", *ALS_FEATURES]
        data = dict(columns=np.asarray(columns), sizes=np.array([1]),
                    x=np.array([[0., 0., 0., 101., 1., 0.]], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "заполнение"):
            read_frame(data, ["first"])

    def test_cache_and_paired_evaluation(self):
        collect_day(self.args, 15, self.path)
        collect_day(self.args, 26, self.path)
        with np.load(self.path / "day_15.npz", allow_pickle=False) as data:
            cols = data["columns"].tolist()[:-5]
            x = read_frame(data, cols)
            part = TrainingPart(x, data["y"], data["sizes"], data["weights"], {})
        old = fit([part._replace(x=x[cols])], knn_features=True, iterations=220)
        new = fit([part], knn_features=True, iterations=220)
        base, extended, users = validation(self.path, cols)
        self.assertIs(base.batch.items, extended.batch.items)
        self.assertIs(base.truth, extended.truth)
        self.assertEqual(len(new.feature_names_), 33)
        table, common = evaluate_models(base, extended, users, old, new)
        self.assertEqual(table.trees.tolist(), [40, 80, 140, 220])
        self.assertEqual(common["recall100"], 1)
        self.assertEqual(common["history"]["with_history"]["requests"], 1)
        self.assertIn("low", common["history"]["with_history"])
        self.assertTrue(np.allclose(table.after - table.before, table.delta))
