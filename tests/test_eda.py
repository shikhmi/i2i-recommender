"""Крошечная история с известным ответом. Тесты не требуют исходных Parquet."""
import unittest

import duckdb

from src.eda import DAY, STEPS, step


class CutoffTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db = cls.db = duckdb.connect()
        db.execute("SET VARIABLE day_us = ?", [DAY])
        db.execute("CREATE TABLE folds AS SELECT 25 AS day, 0::BIGINT AS cut_us")
        # Используем синтетический ноль для удобства проверки границ.
        db.execute("""
            CREATE TABLE catalog AS
            SELECT i::INT AS item_id, IF(i=7,2,1) AS microcat_id,
                   IF(i=8,5,4) AS region_id, 30 AS location_id
            FROM range(-1,11) tbl(i);
            CREATE TABLE history(user_id INT, item_id INT, event_type VARCHAR,
                                 event_time_offset_us BIGINT);
            CREATE TABLE requests(request_id VARCHAR, user_id INT, anchor_item_id INT,
                                  anchor_view_offset_us BIGINT);
            CREATE TABLE requests_extra AS FROM requests;
        """)
        views = [(-1, -DAY//4), (1, -DAY//4 - 1), (2, -5), (3, -5),
                 (4, -10), (5, -9), (6, -8), (2, 0), (9, 5)]
        messages = [(2, 0), (3, 0), (5, -7), (5, 1), (6, DAY),
                    (7, 5), (8, 6), (9, DAY-1), (9, DAY-2)]
        events = [(1, i, 'view', t) for i, t in views]
        events += [(1, i, 'first_text_message', t) for i, t in messages]
        events += [(1, 2, 'favorite', 0), (1, 9, 'favorite', -10)]
        db.executemany('INSERT INTO history VALUES (?,?,?,?)', events)
        db.execute("CREATE TABLE by_item AS SELECT item_id, min(event_time_offset_us) "
                   "AS first_seen FROM history GROUP BY item_id")
        for name in STEPS[1:]:
            step(db, name)

    @classmethod
    def tearDownClass(cls):
        cls.db.close()

    def test_tie_and_left_edge(self):
        self.assertEqual(self.db.sql('SELECT anchor,tied FROM anchors').fetchall(), [(3, 2)])
        self.assertEqual(self.db.sql("SELECT item_id FROM recent ORDER BY 1").fetchall(),
                         [(-1,), (2,), (3,), (4,), (5,), (6,)])

    def test_exclusions_and_deduplication(self):
        # Исключены якорь 3, прошлый контакт 5, правая граница 6 и другие группы 7,8.
        result = self.db.sql("SELECT item_id,message_us FROM targets ORDER BY 1").fetchall()
        self.assertEqual(result, [(2, 0), (9, DAY-2)])

    def test_history_is_strictly_before_cut(self):
        result = self.db.sql("SELECT item_id,views,fav FROM targets ORDER BY 1").fetchall()
        self.assertEqual(result, [(2, 1, False), (9, 0, True)])

    def test_conversion_includes_negative_examples(self):
        results = self.db.sql("SELECT sum(alternatives),sum(contacts) FROM result_conversion")
        self.assertEqual(results.fetchone(), (4, 1))

    def test_macro(self):
        scores = self.db.sql("SELECT macro_seen,history_ceiling_100 FROM result_folds")
        self.assertEqual(scores.fetchone(), (0.5, 1.0))
