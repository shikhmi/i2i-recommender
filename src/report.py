"""Запустить ноутбук с чистого ядра и собрать локальный HTML для чтения."""
import os
import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from plotly.io import to_html
from plotly.offline import get_plotlyjs

from src.eda import ROOT


def main():
    source = ROOT / "notebooks" / "01_eda.ipynb"
    notebook = nbformat.read(source, as_version=4)
    # Запускаем python3 из активного окружения даже при вызове .venv/bin/python.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    client = NotebookClient(notebook, kernel_name="python3", timeout=1200,
                            record_timing=False, resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbformat.validate(notebook)
    if sys.version_info[:2] != (3, 12):
        print("Для сравнения окружений рекомендован Python 3.12")
    # Сохраняем заполненный ноутбук только после успешного выполнения всех ячеек.
    nbformat.write(notebook, source)
    exporter = HTMLExporter(template_name="lab", exclude_input=True, exclude_output_prompt=True)
    exporter.require_js_url = exporter.mathjax_url = exporter.jquery_url = ""
    # Ноутбук хранит компактные данные графиков. Библиотеку встраиваем в HTML один раз.
    charts = {}
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            spec = output.get("data", {}).get("application/vnd.plotly.v1+json")
            if spec is None:
                continue
            key = f"EDA_CHART_{len(charts)}_HERE"
            charts[key] = to_html({"data": spec["data"], "layout": spec["layout"]},
                                  full_html=False, include_plotlyjs=False, div_id=key.lower(),
                                  config={"responsive": True, "displayModeBar": False})
            output["data"] = {"text/html": f"<div>{key}</div>"}
    page, _ = exporter.from_notebook_node(notebook, resources={"metadata": {"name": "EDA · i2i"}})
    css = """<style>
    body.jp-Notebook {max-width: 1040px; margin: auto; padding: 2.5em 1.7em 4em;}
    .jp-RenderedHTMLCommon h1, .jp-RenderedHTMLCommon h2 {color:#18324b; line-height:1.22;}
    .jp-RenderedHTMLCommon h2 {border-top:1px solid #dce7ec; padding-top:1em;}
    .jp-RenderedHTMLCommon p, .jp-RenderedHTMLCommon li {font-size:16px; line-height:1.6;}
    .jp-RenderedHTMLCommon table {font-size:14px; margin-left:0;}
    .jp-RenderedHTMLCommon thead {color:#00796f;}
    .jp-OutputArea-output pre {color:#18324b; padding:.6em; background:#f3f8fa;}
    </style>"""
    # Удаляем внешние скрипты шаблона до вставки локальных графиков.
    page = re.sub(r"<script\b.*?</script>", "", page, flags=re.S | re.I)
    page = page.replace("</head>", css + "</head>")
    for key, html in charts.items():
        page = page.replace(key, html)
    page = page.replace("</head>", "<script>" + get_plotlyjs() + "</script></head>")
    target = ROOT / "reports/eda.html"
    target.write_text(page, encoding="utf-8")
    print("Готово: notebooks/01_eda.ipynb и reports/eda.html")


if __name__ == "__main__":
    main()
