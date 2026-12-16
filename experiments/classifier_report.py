"""Интерактивный разбор двух вариантов Logloss. В отчёт попадают только агрегаты."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import pandas as pd
import plotly.graph_objects as go

from src.eda import ROOT

REPORT = ROOT / "reports" / "classifier"
NAMES = {"matched": "Logloss · те же группы", "with_misses": "Logloss · с промахами"}
COLORS = {"matched": "#007665", "with_misses": "#AF522B"}


def chart(table):
    fig = go.Figure()
    control = table[table.variant == "matched"]
    fig.add_scatter(x=control.trees.tolist(), y=control.before.tolist(), name="PairLogit",
                    mode="lines+markers", line=dict(color="#40499D", width=3),
                    marker=dict(size=9), hovertemplate="PairLogit · %{y:.6f}<extra></extra>")
    for name, label in NAMES.items():
        t = table[table.variant == name]
        fig.add_scatter(x=t.trees.tolist(), y=t.after.tolist(), name=label,
                        line=dict(color=COLORS[name], width=3), marker=dict(size=9),
                        mode="lines+markers", hovertemplate=label + " · %{y:.6f}<extra></extra>")
    for name, label in NAMES.items():
        t = table[table.variant == name]
        fig.add_scatter(x=t.trees.tolist(), y=t.delta.tolist(), name=label, visible=False,
                        mode="markers", marker=dict(size=10, color=COLORS[name]),
                        error_y=dict(type="data", symmetric=False, color=COLORS[name],
                                     array=(t.high - t.delta).tolist(), thickness=2,
                                     arrayminus=(t.delta - t.low).tolist()),
                        customdata=t[["low", "high"]].values.tolist(),
                        hovertemplate=label + " · %{y:+.6f}<br>95% ДИ [%{customdata[0]:+.6f}, "
                                      "%{customdata[1]:+.6f}]<extra></extra>")
    buttons = []
    for label, visible, title in [
        ("NDCG@10", [1, 1, 1, 0, 0], "NDCG@10"),
        ("Δ те же группы", [0, 0, 0, 1, 0], "Разность с PairLogit"),
        ("Δ с промахами", [0, 0, 0, 0, 1], "Разность с PairLogit"),
    ]:
        buttons.append(dict(label=label, method="update",
                            args=[{"visible": list(map(bool, visible))},
                                  {"yaxis.title.text": title, "yaxis.autorange": True}]))
    fig.update_layout(template="plotly_white", font=dict(size=14, family="Arial", color="#1e3650"),
                      height=455, hovermode="x unified", margin=dict(l=87, r=25, t=78, b=112),
                      updatemenus=[dict(type="buttons", buttons=buttons, direction="right",
                                        xanchor="left", yanchor="top", x=0, y=1.24)],
                      legend=dict(orientation="h", y=-0.25, x=0),
                      xaxis=dict(title="Число деревьев", tickvals=control.trees.tolist()),
                      yaxis=dict(title="NDCG@10", tickformat=".5f", zeroline=True,
                                 zerolinewidth=2, zerolinecolor="#7d8799"))
    return fig


def render(table, report):
    fig = chart(table).to_html(full_html=False, include_plotlyjs=True, div_id="cls",
                               config={"displaylogo": False, "responsive": True})
    fixed = table[table.trees == report["fixed_trees"]].set_index("variant")
    effect = report["effect_of_misses"]
    low, high = effect["ci95"]
    fits = report["fits"]
    data = table.assign(variant=table.variant.map(NAMES)).rename(columns={
        "variant": "Метод", "trees": "Деревья", "before": "PairLogit", "after": "Logloss",
        "low": "Низ ДИ", "high": "Верх ДИ", "delta": "Разность", "improved": "Лучше",
        "worsened": "Хуже", "unchanged": "Так же"})
    quality = data[["Метод", "Деревья", "PairLogit", "Logloss", "Разность", "Низ ДИ", "Верх ДИ"]]
    counts = data.loc[data["Деревья"] == 220, ["Метод", "Лучше", "Хуже", "Так же"]]
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CatBoostClassifier и PairLogit · День 26</title>
<style>body{{font:17px/1.55 system-ui;color:#1e3650;max-width:1000px;padding:2rem 5%;margin:auto}}
h1,h2{{line-height:1.2;letter-spacing:-.02em}}h2{{font-size:1.35rem;margin-top:2rem}}
small{{color:#007665;font-weight:bold;letter-spacing:.09em}}section{{overflow:auto}}
aside{{background:#ebf5f3;border-left:4px solid #007665;padding:1rem}}
table{{width:100%;font-size:.86rem;font-variant-numeric:tabular-nums;border-collapse:collapse}}
th,td{{text-align:right;padding:.6rem;border-bottom:1px solid #dae0ea;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}}thead{{background:#eef2f8}}</style>
<body><small>СРАВНЕНИЕ МОДЕЛЕЙ · ДЕНЬ 26</small>
<h1>Как лучше выбрать первую десятку?</h1>
<p>PairLogit учится сравнивать объявления внутри запроса. Классификатор с Logloss оценивает
каждую пару «запрос, объявление». Во всех трёх вариантах совпадают 28 признаков, списки
кандидатов и Recall@100 ({report["recall100"]:.6f}).</p>
<aside><b>NDCG@10 при 220 деревьях</b><br>
PairLogit {fixed.before.iloc[0]:.6f} · Logloss на тех же группах {fixed.loc["matched","after"]:.6f}
· Logloss с промахами {fixed.loc["with_misses","after"]:.6f}</aside>
<p>Для первого классификатора взяли {fits['matched']['rows']:,} строк из групп с обоими классами.
Во втором добавили {fits['with_misses']['rows'] - fits['matched']['rows']:,} отрицательных примеров
из запросов, где ни одно целевое объявление не попало в сотню.</p>
<section>{fig}</section>
<h2>Разность с PairLogit при одинаковой длине модели</h2>
<section>{quality.to_html(index=False, border=0, float_format="{:.6f}".format)}</section>
<p>Для интервалов использованы 2 000 парных бутстреп-выборок по покупателям. Если интервал
включает ноль, данных недостаточно для уверенного вывода о направлении изменения.
День 26 использован для подбора, поправка на множественные сравнения не применялась.</p>
<h2>Что изменилось при 220 деревьях</h2>
<section>{counts.to_html(index=False, border=0)}</section>
<p>В оценку вошли {report['nonempty']:,} запросов с целями из {report['requests']:,}.
Среди них {report['misses']:,} запросов с полным промахом, их NDCG равен нулю для всех моделей.</p>
<p><b>Влияние самих дополнительных отрицательных примеров.</b>
При прямом сравнении двух классификаторов разница «с промахами минус те же группы»
составила {effect['delta']:+.6f}, 95% ДИ [{low:+.6f}, {high:+.6f}].</p>
<p>Обучение проводилось на днях 15, 18, 21 и 24. Каждая строка в Logloss имеет одинаковый
вес. Баллы подходят для сортировки в пределах запроса. Они не калиброваны для оценки
вероятности контакта на всём трафике.</p></body></html>"""


def export(source, out):
    out.mkdir(exist_ok=True, parents=True)
    for name in ("metrics_26.csv", "audit_26.json", "importance_matched.csv",
                 "importance_with_misses.csv"):
        copyfile(source / name, out / name)
    days = json.loads((source / "folds.json").read_text(encoding="utf-8"))["days"]
    pd.DataFrame(days).drop(columns="sha256").convert_dtypes().to_csv(out / "training.csv", index=False)
    table = pd.read_csv(out / "metrics_26.csv")
    report = json.loads((out / "audit_26.json").read_text(encoding="utf-8"))
    path = out / "classifier_26.html"
    path.write_text(render(table, report), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / ".cache" / "classifier")
    export(parser.parse_args().source, REPORT)
