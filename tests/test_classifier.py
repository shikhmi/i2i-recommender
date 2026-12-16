"""Маленькие искусственные запросы. Исходный датасет и сохранённые модели не нужны."""
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.classifier_data import DAYS, collect_day, sample, targets, validation
from experiments.classifier_eval import VARIANTS, compare, load_classifier, train, training_set
from src.pipeline import session
from src.rank_features import Batch
from src.ranker import Fold, fit, read_fold, score, training_rows
from src.ranking import read_json, write_json
from test_ranking import toy_files


def example():
    # В четырёх группах различаются метки, а также может не быть кандидатов.
    batch = Batch(["hit", "miss", "all_positive", "empty"], np.array([3, 2, 1, 0]),
                  np.array([8, -2, 4, 5, 9, 3]), pd.DataFrame({"f": [8., 1., 0., 1., 3., 5.]}))
    truth = {"hit": [-2, 7], "miss": [13], "all_positive": [3], "empty": [11]}
    fold = Fold(15, 4, truth, batch, "personal_knn")
    y, mixed, misses = targets(fold)
    data = dict(y=y, mixed=mixed, misses=misses, sizes=batch.sizes,
                columns=np.array(["f"]), x=batch.x.to_numpy())
    return fold, data


class TestClassifier(unittest.TestCase):
    def test_matched_identical_to_pairlogit(self):
        fold, data = example()
        part = training_rows(fold)
        x, y = sample(data, ["f"], False)
        pd.testing.assert_frame_equal(x, part.x)
        np.testing.assert_array_equal(y, part.y)
        self.assertEqual(y.tolist(), [0, 1, 0])

    def test_misses_keep_real_candidates_only(self):
        _, data = example()
        x, y = sample(data, ["f"], True)
        self.assertEqual(x.f.tolist(), [8., 1., 0., 1., 3.])
        self.assertEqual(y.tolist(), [0, 1, 0, 0, 0])
        self.assertEqual(data["misses"].tolist(), [False, True, False, True])

    def test_wrong_masks_and_features_fail(self):
        _, data = example()
        with self.assertRaisesRegex(ValueError, "признаков"):
            sample(data, ["target"], True)
        data["mixed"][1] = True
        with self.assertRaisesRegex(ValueError, "масками"):
            sample(data, ["f"], False)

    def test_validation_never_enters_training(self):
        with tempfile.TemporaryDirectory() as folder:
            meta = dict(days=[dict(day=d) for d in (26, 18, 21, 24, 26)])
            with self.assertRaisesRegex(ValueError, "другой день"):
                training_set(Path(folder), meta, "matched")

    def test_train_reload_and_compare(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp)
            toy_files(path)
            args = Namespace(data=path, memory="1GB", threads=1)
            with session(args) as db:
                part = training_rows(read_fold(db, 15, "personal_knn"))
            columns = part.x.columns.tolist()
            meta = dict(features=columns, days=[collect_day(args, d, path, columns) for d in DAYS])
            write_json(path / "folds.json", meta)
            train(path, meta)
            records = read_json(path / "models.json")["fits"]
            models = {k: load_classifier(path / f"{k}.cbm", records[k], columns) for k in VARIANTS}
            fold, users = validation(path, meta)
            model = models["matched"]
            logits = score(fold.batch, model, trees=40)
            proba = model.predict_proba(fold.batch.x, ntree_end=40, thread_count=1)[:, 1]
            np.testing.assert_allclose(1 / (1 + np.exp(-logits)), proba)
            self.assertTrue(np.any((logits != 0) & (logits != 1)))
            control = fit([part], knn_features=True, iterations=220)
            table, common = compare(fold, users, control, models)
            self.assertEqual(len(table), 8)
            self.assertEqual(common["recall100"], 1)
            self.assertEqual(common["effect_of_misses"]["delta"], 0)
            np.testing.assert_allclose(table.delta, table.after - table.before)
            with self.assertRaisesRegex(ValueError, "Изменился файл"):
                load_classifier(path / "matched.cbm", dict(sha256="broken"), columns)
