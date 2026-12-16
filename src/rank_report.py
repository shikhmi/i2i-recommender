"""Автономный отчёт по результатам train и audit. Использует только агрегаты."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px

from .eda import ROOT


def report(folder: Path):
    grid = pd.read_csv(folder / "comparison_26.csv")
    audit = json.loads((folder / "report_26.json").read_text(encoding="utf-8"))
    plan = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    if audit.get("model_sha256") != plan["model_sha256"] or "paired" not in audit:
        raise ValueError("Для актуальной модели personal_knn требуется повторный audit")
    chart = grid.loc[grid.trees > 0].copy()
    chart["Признаки"] = chart.features.map({"base": "23 исходных", "knn": "28 с UserKNN"})
    fig = px.line(chart, x="trees", y="ndcg10", color="Признаки", markers=True,
                  color_discrete_sequence=["#56688c", "#007765"], template="plotly_white",
                  labels={"trees": "Число деревьев", "ndcg10": "NDCG@10"})
    fig.update_traces(hovertemplate="%{fullData.name} · %{y:.6f}<extra></extra>", line_width=3, marker_size=9)
    fig.update_layout(hovermode="x unified", height=355, margin=dict(t=45, l=70, r=30, b=55),
                      legend=dict(orientation="h", y=1.15), font_family="system-ui")
    fig.update_xaxes(tickvals=sorted(chart.trees.unique()))
    fig.update_yaxes(tickformat=".4f")
    plot = fig.to_html(full_html=False, include_plotlyjs=True, div_id="quality",
                       config={"displayModeBar": False, "responsive": True})

    labels = {"retrain_140": "Переобучение на новой сотне · 140 деревьев",
              "features_140": "Добавление пяти признаков · 140 деревьев",
              "features_220": "Добавление пяти признаков · 220 деревьев",
              "best_catboost_vs_original": "Лучший новый CatBoost против исходного"}
    changes = audit["paired"]["changes"]
    table = []
    for key, name in labels.items():
        if key in changes:
            change = changes[key]
            lo, hi = change["ci95"]
            table.append(f"<tr><td>{name}</td><td>{change['before']:.6f}</td><td>{change['after']:.6f}</td>"
                         f"<td><b>{change['delta']:+.6f}</b></td><td>[{lo:+.6f}, {hi:+.6f}]</td></tr>")
    count = f"{audit['nonempty']:,}".replace(",", " ")
    misses = f"{audit['queries_by_ndcg_change']['no_hit']:,}".replace(",", " ")
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>UserKNN и CatBoost · день 26</title>
<style>
body {{margin:0;background:#f2f5f7;color:#182c40;font:16px/1.5 system-ui}}
main {{max-width:1020px;margin:auto;padding:24px 4% 45px}}
article {{background:white;border:1px solid #d9e3e9;border-radius:14px;padding:16px 22px;margin-top:18px}}
h1,h2,p {{margin:6px 0}} h1 {{font-size:clamp(24px,4vw,35px)}} h2 {{font-size:19px}}
p {{font-size:14px;color:#455c71}} b,small {{color:#007765}} small {{font-weight:650;letter-spacing:.08em}}
table {{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}}
td,th {{padding:11px 8px;text-align:right;border-bottom:1px solid #dfebef}} td:first-child,th:first-child {{text-align:left}}
.scroll {{overflow:auto;margin:10px 0 16px}} </style>
<main><small>ВАЛИДАЦИЯ · ДЕНЬ 26</small><h1>Как UserKNN меняет ранжирование</h1>
<p>Сравнение на {count} запросах с целями. Во всех вариантах один список кандидатов на запрос.
Recall@100 равен <b>{audit['recall100']:.6f}</b>. У {misses} запросов в сотне нет ни одной цели.</p>
<article><h2>Качество первой десятки</h2>
<p>Лучший CatBoost на этом срезе получил <b>{audit['catboost_ndcg10']:.6f}</b> при {len(plan['features'])} признаках
и {audit['best_catboost_trees']} деревьях. Наведи курсор на точки для сравнения.</p>{plot}</article>
<article><h2>Какая часть изменения связана с признаками</h2>
<div class="scroll"><table><thead><tr><th>Сравнение</th><th>До</th><th>После</th><th>Δ NDCG@10</th>
<th>95% интервал для Δ</th></tr></thead><tbody>{''.join(table)}</tbody></table></div>
<p>Исходный CatBoost обучался на кандидатах без UserKNN. У него 23 признака и 140 деревьев.
Пять новых признаков описывают позицию в списке соседей, силу голосов, число покупателей,
число написавших продавцу и максимальное сходство.</p>
<p>Границы интервалов рассчитаны по {audit['paired']['repeats']} повторным выборкам покупателей.
Если интервал включает ноль, направление эффекта остаётся неопределённым.
Выбор модели сделан на этом же дне. Для итоговой оценки нужен независимый срез.</p></article></main></html>"""


if __name__ == "__main__":
    path = ROOT / "reports" / "ranking" / "ranking_26.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report(ROOT / ".cache" / "ranking"), encoding="utf-8")
    print(path)
