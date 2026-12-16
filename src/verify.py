"""Сравнивает входы и результаты с контрольными суммами эталонного расчёта."""
import argparse
import json
from pathlib import Path

from src.eda import ROOT, checksum, data_path


def verify(folder, out, reference):
    expected = json.loads(reference.read_text())
    failures = []
    for base, key in [(folder, 'source_sha256'), (out, 'csv_sha256')]:
        for name, digest in expected[key].items():
            path = base / name
            if not path.exists() or checksum(path) != digest:
                failures.append(str(path))
    manifest = out / 'manifest.json'
    if not manifest.exists() or json.loads(manifest.read_text()) != expected:
        failures.append(str(manifest))
    if failures:
        raise SystemExit('Различия или отсутствующие файлы:\n' + '\n'.join(failures))
    print(f"OK — совпали {len(expected['source_sha256'])} Parquet, "
          f"{len(expected['csv_sha256'])} CSV и параметры расчёта.")


def verify_predictions(folder, reference):
    """Сравнить новый прогноз с опубликованными суммами, независимо от локального run.json."""
    files = json.loads(reference.read_text(encoding="utf-8"))["files"]
    for name in ("answer.csv", "answer_extra.csv"):
        path = folder / name
        if not path.is_file() or checksum(path) != files[name]["sha256"]:
            raise SystemExit(f"Отличается от эталонного прогноза или отсутствует {path}")
    print("OK — оба CSV побайтово совпадают с эталоном по SHA-256.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=data_path())
    parser.add_argument('--out', type=Path, default=ROOT / 'reports' / 'tables')
    parser.add_argument('--reference', type=Path, default=ROOT / 'reference.json')
    parser.add_argument('--predictions', type=Path,
                        help='Дополнительно сверить оба CSV из этой папки с reports/ranking/submission.json')
    args = parser.parse_args()
    verify(args.data, args.out, args.reference)
    if args.predictions is not None:
        verify_predictions(args.predictions, ROOT / 'reports/ranking/submission.json')
