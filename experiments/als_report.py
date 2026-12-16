"""Отчёт с переключателем метрик. Для построения достаточно агрегатов."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import pandas as pd
import plotly.graph_objects as go

from src.eda import ROOT

REPORT = ROOT / "reports" / "als"
GROUPS = {"user": "По покупателю", "item": "По якорю", "both": "Оба источника"}
METRICS = [("catboost_ndcg10", "NDCG@10 · CatBoost"), ("recall100", "Recall@100"),
           ("ndcg10", "NDCG@10 · RRF")]


def chart(table):
    groups = table.method.str.split("_").str[0]
    base = table.loc[table.method == "personal_knn"].iloc[0]
    fig = go.Figure()
    buttons = []
    for i, (metric, title) in enumerate(METRICS):
        for (name, label), color in zip(GROUPS.items(), ("#008373", "#b45424", "#5962ae")):
            rows = table.loc[groups == name]
            x = (rows.user_weight + rows.item_weight).tolist()
            fig.add_scatter(x=[0, *x], y=[base[metric], *rows[metric]], name=label,
                            visible=(i == 0), mode="lines+markers", line=dict(width=3, color=color),
                            marker_size=8, hovertemplate=label + " · %{y:.6f}<extra></extra>")
        active = [j // len(GROUPS) == i for j in range(len(GROUPS) * len(METRICS))]
        buttons.append(dict(label=title, method="update", args=[{"visible": active},
                            {"yaxis.title.text": title, "yaxis.autorange": True}]))
    fig.update_layout(template="plotly_white", height=425, margin=dict(t=74, l=78, r=25, b=90),
                      updatemenus=[dict(type="buttons", direction="right", buttons=buttons,
                                        x=0, xanchor="left", y=1.23, yanchor="top")],
                      font_family="system-ui", hovermode="x unified",
                      xaxis=dict(title="Суммарный вес ALS в RRF", tickvals=list(fig.data[0].x)),
                      yaxis=dict(title=METRICS[0][1], tickformat=".6f"),
                      legend=dict(orientation="h", y=-0.22, x=0))
    return fig


def render(table, info):
    plot = chart(table).to_html(include_plotlyjs=True, full_html=False, div_id="als",
                                config={"displayModeBar": False, "responsive": True})
    rows = []
    best = table.catboost_ndcg10.idxmax()
    for i, row in table.iterrows():
        prefix = row.method.split("_")[0]
        label = GROUPS.get(prefix, "Исходный вариант")
        delta = info["paired"].get(row.method, {}).get("ndcg10")
        interval = "[{:+.6f}, {:+.6f}]".format(*delta["ci95"]) if delta else "—"
        diff = f"{delta['delta']:+.6f}" if delta else "—"
        css = ' class="best"' if i == best else ""
        rows.append(f"<tr{css}><td>{label}</td><td>{row.user_weight + row.item_weight:g}</td>"
                    f"<td>{row.recall100:.6f}</td><td>{row.catboost_ndcg10:.6f}</td>"
                    f"<td>{diff}</td><td>{interval}</td><td>{row.rescued}</td><td>{row.lost}</td></tr>")
    winner = table.loc[best]
    baseline = table.loc[table.method == "personal_knn"].iloc[0]
    gain = (winner.catboost_ndcg10 / baseline.catboost_ndcg10 - 1) * 100
    return f"""<!doctype html><html lang="ru"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Implicit ALS · день 26</title><style>
body {{background:#f3f6f9;color:#182f44;font:15px/1.5 system-ui;margin:0}}
main {{max-width:1120px;margin:auto;padding:28px 4% 50px}}
h1,h2,p {{margin:6px 0}} h1 {{font-size:clamp(24px,4vw,34px)}} h2 {{font-size:19px}}
section {{padding:18px 22px;background:white;border:1px solid #dfe6eb;border-radius:12px;margin-top:18px}}
p {{color:#485f72}} b,small {{color:#00695d}} small {{letter-spacing:.08em;font-weight:700}}
.scroll {{overflow:auto}} .plot {{min-width:650px}}
table {{border-collapse:collapse;min-width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}}
td,th {{padding:9px 7px;border-bottom:1px solid #e1e7ea;text-align:right}} td:first-child,th:first-child {{text-align:left}}
.best {{background:#e0f5ee;color:#065d52;font-weight:600}}
</style></head><body><main><small>ЭКСПЕРИМЕНТ · ДЕНЬ 26</small>
<h1>Что добавляет Implicit ALS к UserKNN</h1>
<p>Оценка по {info['nonempty']} запросам с целями. У всех вариантов один CatBoostRanker
на {info['trees']} деревьях и ограничение в 100 кандидатов на запрос.</p>
<section><h2>Качество при разных весах ALS</h2>
<p>Нулевой вес соответствует исходной системе. При подключении двух источников вес
делится между ними поровну. Переключи метрику и наведи курсор на точку.</p>
<div class="scroll"><div class="plot">{plot}</div></div></section>
<section><h2>Сравнение с исходным ранжировщиком</h2>
<p>Лучший NDCG@10 в этой сетке составил <b>{winner.catboost_ndcg10:.6f}</b>.
Относительное изменение {gain:+.2f}%. Прирост в таблице указан в абсолютных единицах NDCG@10.</p>
<div class="scroll"><table><thead><tr><th>Сигнал ALS</th><th>Вес</th><th>Recall@100</th>
<th>NDCG@10</th><th>Δ NDCG</th><th>95% интервал для Δ</th><th>Нашли</th><th>Потеряли</th>
</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>«Нашли» показывает число запросов, для которых появилось первое попадание в сотню.
«Потеряли» показывает, сколько запросов лишились всех попаданий. В исходной системе
было {baseline.misses} полных промахов.</p>
<p>Интервалы рассчитаны по 2 000 парным бутстрэп-выборкам из {info['buyers']} покупателей.
Если интервал содержит ноль, направление эффекта остаётся неопределённым.
Поправки на подбор по девяти вариантам нет. Для итоговой оценки нужен независимый день.</p>
</section></main></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / ".cache" / "als26")
    source = parser.parse_args().source
    REPORT.mkdir(exist_ok=True, parents=True)
    table = pd.read_csv(source / "metrics_26.csv")
    info = json.loads((source / "results_26.json").read_text())
    html = render(table, info)
    for name in ("metrics_26.csv", "results_26.json"):
        if (source / name).resolve() != (REPORT / name).resolve():
            copyfile(source / name, REPORT / name)
    path = REPORT / "als_26.html"
    path.write_text(html, encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
