"""Запись двух согласованных CSV и независимая проверка правил задания."""
import csv
import re

from .retrieval import sources, contributions, fuse


def predict(db, out, recipe):
    points = contributions(recipe)
    primary = {row[0] for row in db.sql("SELECT request_id FROM requests").fetchall()}
    rows = {}
    for qid, pools in sources(db, include_knn="knn" in points):
        rows[qid] = ' '.join(map(str, fuse(pools, points, 10)))
        if len(rows) % 100000 == 0:
            print(f"  собрано {len(rows)} выдач", flush=True)
    for filename, ids in [("answer.csv", primary), ("answer_extra.csv", rows)]:
        with (out / filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
            for qid in sorted(ids):
                writer.writerow([qid, rows[qid]])


def read_answer(path):
    pattern = re.compile(r"-?(?:0|[1-9][0-9]*)(?: -?(?:0|[1-9][0-9]*)){0,9}")
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, []) != ["request_id", "item_ids"]:
            raise ValueError(f"Заголовок: {path.name}")
        for row in reader:
            if len(row) != 2 or not row[0] or (row[1] and not pattern.fullmatch(row[1])):
                raise ValueError(f"{path.name}, строка {reader.line_num}: неверный формат")
            ids = [int(x) for x in row[1].split()]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Повтор item_id для {row[0]}")
            yield row


def check(db, out):
    """Читает файлы с диска. Не доверяет объектам, построенным при выдаче."""
    small, large = out / 'answer.csv', out / 'answer_extra.csv'
    if small.stat().st_size > 5_000_000:
        raise ValueError("answer.csv превышает 5 МБ")
    # Проверять только совпадение строк ответов недостаточно, если один ID
    # в двух входных выборках обозначает разных покупателей или разные якоря.
    for table in ("requests", "requests_extra"):
        if db.sql(f"SELECT count(*) != count(DISTINCT request_id) FROM {table}").fetchone()[0]:
            raise ValueError(f"Дубликат или NULL в request_id таблицы {table}")
    missing = db.sql("""
        SELECT request_id, user_id, anchor_item_id, anchor_view_offset_us FROM requests
        EXCEPT
        SELECT request_id, user_id, anchor_item_id, anchor_view_offset_us FROM requests_extra
        LIMIT 1
    """).fetchone()
    if missing:
        raise ValueError("Основные запросы не согласованы с requests_extra")
    expected = {row[0] for row in db.sql("SELECT request_id FROM requests").fetchall()}
    main = {}
    for qid, items in read_answer(small):
        if qid not in expected or qid in main:
            raise ValueError(f"Неизвестный или повторный request_id: {qid}")
        main[qid] = items
    if set(main) != expected:
        raise ValueError("Пропущены запросы основного набора")
    extra = {r[0] for r in db.sql("SELECT request_id FROM requests_extra").fetchall()}
    short = 0
    for qid, items in read_answer(large):
        if qid not in extra or (qid in main and items != main[qid]):
            raise ValueError(f"Неизвестный ID, дубль или расхождение: {qid}")
        extra.remove(qid)
        short += len(items.split()) < 10
    if extra:
        raise ValueError("Пропущены расширенные запросы")
    db.read_csv(str(large), header=True, all_varchar=True, delimiter=',').create_view("submitted")
    db.execute("""
        CREATE OR REPLACE TEMP TABLE contacts_check AS
        SELECT DISTINCT user_id, item_id FROM history
        WHERE event_type='first_text_message' AND event_time_offset_us < 0;
        CREATE OR REPLACE TEMP TABLE checked AS
        SELECT q.request_id, q.user_id, q.anchor_item_id, c.microcat_id, c.region_id,
               CASE WHEN coalesce(s.item_ids, '') = '' THEN []::VARCHAR[]
                    ELSE string_split(s.item_ids, ' ') END AS parts,
               len(parts) AS n
        FROM submitted s JOIN requests_extra q USING(request_id)
        JOIN catalog c ON c.item_id=q.anchor_item_id;
    """)
    bad = db.sql("""
        WITH predictions AS (
            SELECT *, nullif(unnest(parts), '')::BIGINT AS item_id FROM checked WHERE n > 0
        )
        SELECT p.request_id, p.item_id FROM predictions p
        LEFT JOIN catalog c USING (item_id)
        LEFT JOIN contacts_check b USING (user_id, item_id)
        WHERE p.item_id=p.anchor_item_id OR c.item_id IS NULL OR b.item_id IS NOT NULL
           OR c.microcat_id IS DISTINCT FROM p.microcat_id
           OR c.region_id IS DISTINCT FROM p.region_id OR p.region_id IS NULL LIMIT 1
    """).fetchone()
    if bad:
        raise ValueError(f"Недопустимое объявление: {bad}")
    # Проверяем точный размер для всех коротких выдач, включая пустые.
    wrong = db.sql("""
        SELECT q.request_id FROM (FROM checked WHERE n < 10) q
        JOIN catalog c USING (microcat_id, region_id)
        ANTI JOIN contacts_check b ON b.item_id=c.item_id AND b.user_id=q.user_id
        GROUP BY q.request_id, q.n, q.anchor_item_id
        HAVING count(*) FILTER (c.item_id <> q.anchor_item_id) <> q.n
        LIMIT 1
    """).fetchone()
    count = db.sql("SELECT count(*) FROM checked").fetchone()[0]
    if wrong or count != db.sql("SELECT count(*) FROM requests_extra").fetchone()[0]:
        raise ValueError(f"Неполная выдача или потеря якоря: {wrong}")
    print(f"OK: {len(main)} основных, {count} расширенных, {short} коротких", flush=True)
