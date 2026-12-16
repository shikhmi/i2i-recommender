"""Сравнение CatBoost на фиксированных кандидатах. Для графика достаточно агрегатов."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import pandas as pd
import plotly.graph_objects as go

from src.eda import ROOT

REPORT = ROOT / "reports" / "als-ranking"
GROUP_NAMES = {"with_history": "Есть личные альтернативы", "no_history": "Нет личных альтернатив",
               "empty_pool": "Нет кандидатов"}


def chart(metrics):
    fig = go.Figure()
    trees = metrics.trees.tolist()
    for column, title, color in (("before", "28 признаков", "#4058A7"),
                                 ("after", "33 признака с ALS", "#00786B")):
        fig.add_scatter(x=trees, y=metrics[column].tolist(), name=title, mode="lines+markers",
                        line=dict(width=3, color=color), marker=dict(size=9),
                        hovertemplate=title + " · %{y:.6f}<extra></extra>")
    fig.add_scatter(x=trees, y=metrics.delta.tolist(), name="Разность и 95% ДИ", visible=False,
                    error_y=dict(type="data", symmetric=False, thickness=1.8, width=6,
                                 array=(metrics.high - metrics.delta).tolist(),
                                 arrayminus=(metrics.delta - metrics.low).tolist()),
                    mode="markers", marker=dict(size=10, color="#00786B"),
                    customdata=metrics[["low", "high"]].values.tolist(),
                    hovertemplate="Δ %{y:+.6f}<br>95% ДИ [%{customdata[0]:+.6f}, "
                                  "%{customdata[1]:+.6f}]<extra></extra>")
    buttons = []
    for label, visible, axis in [("NDCG@10", [True, True, False], "NDCG@10"),
                                 ("Разность", [False, False, True], "Δ NDCG@10")]:
        buttons.append(dict(label=label, method="update",
                            args=[{"visible": visible}, {"yaxis.title.text": axis,
                                                        "yaxis.autorange": True}]))
    fig.update_layout(template="plotly_white", hovermode="x unified", height=430,
                      font=dict(family="Arial", size=14, color="#213453"),
                      updatemenus=[dict(type="buttons", direction="right", x=0, xanchor="left",
                                        y=1.2, yanchor="top", buttons=buttons)],
                      margin=dict(l=76, r=26, t=70, b=96),
                      legend=dict(orientation="h", y=-0.25, x=0),
                      xaxis=dict(tickvals=trees, title="Количество деревьев", fixedrange=True),
                      yaxis=dict(title="NDCG@10", tickformat=".5f", autorange=True,
                                 zeroline=True, zerolinecolor="#718299", zerolinewidth=2))
    return fig


def history_table(report):
    table = pd.DataFrame.from_dict(report["history"], orient="index")
    return table.rename(index=GROUP_NAMES)[["requests", "before", "after", "delta", "low", "high"]]


def render(metrics, report, importance):
    row = metrics.set_index("trees").loc[report["fixed_trees"]]
    if row.low <= 0 <= row.high:
        note = "Интервал включает ноль. Убедительных оснований менять модель по этому срезу нет."
    else:
        note = "Интервал не включает ноль. Направление эффекта нужно проверить на новом срезе."
    table = metrics.rename(columns=dict(trees="Деревья", before="Без ALS", after="С ALS",
                           delta="Разность", low="Низ ДИ", high="Верх ДИ", improved="Лучше",
                           worsened="Хуже", unchanged="Так же"))
    groups = history_table(report).rename(columns=dict(requests="Запросы", before="Без ALS",
                                                       after="С ALS", delta="Разность",
                                                       low="Низ ДИ", high="Верх ДИ"))
    imp = importance[importance.feature.str.startswith("als_")].copy()
    imp.insert(0, "Место", imp.index + 1)
    imp.columns = ["Место", "Признак", "Важность"]
    plot = chart(metrics).to_html(full_html=False, include_plotlyjs=True, div_id="comparison",
                                  config={"displaylogo": False, "responsive": True})

    def html(frame, index=False):
        return frame.to_html(index=index, border=0, float_format="{:.6f}".format)

    return f"""<!DOCTYPE html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Признаки ALS в CatBoost · День 26</title>
<style>
body{{margin:0 auto;padding:2.5rem 5%;max-width:980px;font:17px/1.55 system-ui;color:#203652}}
h1,h2{{line-height:1.15;letter-spacing:-.025em}}h2{{margin-top:2rem;font-size:1.28rem}}
small{{color:#00786b;font-weight:700;letter-spacing:.1em}}section{{overflow:auto}}
aside{{background:#ebf6f4;padding:1rem;border-left:4px solid #00786b}}
table{{border-collapse:collapse;font-size:.86rem;font-variant-numeric:tabular-nums;width:100%}}
th,td{{padding:.6rem;text-align:right;white-space:nowrap;border-bottom:1px solid #dadfe8}}
td:first-child,th:first-child{{text-align:left}}thead{{background:#f0f3f9}}
</style><body><small>ВАЛИДАЦИЯ · ДЕНЬ 26</small>
<h1>Улучшают ли признаки ALS ранжирование?</h1>
<p>CatBoostRanker обучен на днях 15, 18, 21 и 24. На каждом срезе факторы вычислены заново
по семи предыдущим суткам. Пять признаков добавлены к исходным 28. Список кандидатов
одинаков для обеих моделей, Recall@100 равен {report['recall100']:.6f}.</p>
<aside><b>При 220 деревьях NDCG@10 изменился с {row.before:.6f} до {row.after:.6f}.</b>
Разность {row.delta:+.6f}, 95% ДИ [{row.low:+.6f}, {row.high:+.6f}]. {note}</aside>
{plot}
<h2>Изменения по запросам</h2><section>{html(table)}</section>
<p>Из {report['requests']:,} запросов у {report['nonempty']:,} были цели. В среднее входят
{report['misses']:,} запросов без попадания в сотню. Для интервала разности сделали
{report['repeats']} парных бутстреп-выборок по покупателям. Длину модели сравнивали по
префиксам деревьев. День 26 использован для подбора, интервалы без поправки на множественные сравнения.</p>
<h2>Роль личной истории при 220 деревьях</h2><section>{html(groups, True)}</section>
<p>Личные альтернативы — это объявления, оставшиеся в источнике history после фильтрации.
Значение ноль возможно и у покупателя с просмотрами. Для каждой группы рассчитан свой парный 95% ДИ. Разбиение носит исследовательский характер.</p>
<h2>Как модель использует ALS</h2><section>{html(imp)}</section>
<p>Место по PredictionValuesChange среди 33 признаков. Важность показывает чувствительность
предсказаний модели. Вклад в NDCG оцениваем по сравнению двух моделей выше.</p>
</body></html>"""


def export(source, out):
    out.mkdir(exist_ok=True, parents=True)
    for name in ("metrics_26.csv", "audit_26.json", "importance_33.csv"):
        copyfile(source / name, out / name)
    folds = json.loads((source / "folds.json").read_text(encoding="utf-8"))
    days = pd.DataFrame(folds["days"])
    cols = ["day", "requests", "nonempty", "candidates", "embedded", "segments",
            "train_groups", "train_rows", "train_positives", "fit_seconds", "seconds"]
    days[cols].convert_dtypes().to_csv(out / "training.csv", index=False)
    metrics = pd.read_csv(out / "metrics_26.csv")
    audit = json.loads((out / "audit_26.json").read_text(encoding="utf-8"))
    importance = pd.read_csv(out / "importance_33.csv")
    path = out / "als_features_26.html"
    path.write_text(render(metrics, audit, importance), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / ".cache" / "als-ranking")
    opts = parser.parse_args()
    export(opts.source, REPORT)
