"""Маленькие примеры для эксперимента ALS без чтения реального лога."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.cool_run import pause_budget
from experiments.als import SQL, recommend, retrieve, top_ids
from experiments.als_compare import mixtures, novelty, points
from src.eda import DAY
from src.retrieval import contributions, prepare
from test_candidates import fixture


class TestALS(unittest.TestCase):
    def test_feedback_at_cutoff_and_confidence(self):
        values = []
        for future in (False, True):
            with fixture(future) as db:
                prepare(db, 26)
                db.executemany("INSERT INTO history VALUES (9, ?, 'view', ?)",
                               [(2, -10*DAY), (-1, -10*DAY-1), (3, -6*DAY)])
                rows = db.sql(SQL.read_text()).fetchnumpy()
                pairs = dict(zip(zip(rows["user_id"], rows["item_id"]), rows["confidence"]))
                self.assertNotIn((9, -1), pairs)
                self.assertNotIn((1, 8), pairs)
                self.assertIn((9, 2), pairs)
                self.assertAlmostEqual(pairs[9, 3], 1 + 4 * math.log1p(.5), places=5)
                self.assertAlmostEqual(pairs[1, -1], 1 + 4 * math.log1p(1 + 3), places=5)
                self.assertAlmostEqual(pairs[2, 8], 1 + 4 * math.log1p(1 + 8), places=5)
                values.append(pairs)
        self.assertEqual(*values)

    def test_ties_and_short_list(self):
        ids = np.array([-7, 0, 4, 8, 9])
        scores = np.array([1., 1., 8., 1., 10.])
        banned = np.array([False, False, False, False, True])
        self.assertEqual(top_ids(ids, scores, banned, 2).tolist(), [4, -7])
        self.assertEqual(top_ids(ids, scores, banned).tolist(), [4, -7, 0, 8])
        self.assertEqual(top_ids(ids, scores, ~np.zeros(5, bool)).tolist(), [])

    def test_anchor_and_contact_filters(self):
        # Кандидат 8 ближе к пользователю, а -4 ближе к якорю 3.
        model = SimpleNamespace(item_factors=np.array([[3., 0.], [2., 9.], [1., 0.], [0., 4.]]),
                                user_factors=np.array([[0., 1.]]))
        requests = [("q", 1, 3, [0, 11, -20])]
        row, = recommend(np.array([1]), np.array([-4, 0, 3, 8]), model, requests)
        self.assertEqual(row[1].tolist(), [8, -4])
        self.assertEqual(row[2].tolist(), [-4, 8])

    def test_training_independent_of_query_subset_and_future(self):
        snapshots = []
        for future in (False, True):
            with fixture(future) as db:
                prepare(db, 26)
                rows = db.sql(SQL.read_text()).fetchnumpy()
            requests = [("a", 1, 3, 1, 7, [4]), ("b", 2, 8, 1, 7, [8])]
            predictions, _ = retrieve(rows, requests[:1] if future else requests)
            snapshots.append([x.tolist() for x in predictions["a"]])
        self.assertEqual(*snapshots)
        for ids in snapshots[0]:
            self.assertEqual(set(ids), {-1, 2, 8})

    def test_fusion_and_novelty(self):
        self.assertEqual(points(0, 0), contributions("personal_knn"))
        self.assertEqual(len(list(mixtures())), 10)
        self.assertAlmostEqual(points(.3, .3)["als_user"][0], .06)
        result = novelty([{1, 2}, {3}], [[2], [4]], [[1, 2], [3]])
        self.assertEqual(result, {"extra_targets": 2, "rescued_before_limit": 1,
                                  "union_recall": 1.0})

    def test_pause_budget(self):
        self.assertEqual(pause_budget(1., .15), 0)
        elapsed = paused = 0
        for _ in range(100):
            elapsed += .4
            rest = pause_budget(elapsed, paused)
            elapsed += rest
            paused += rest
            self.assertLessEqual(paused / elapsed, .10)
