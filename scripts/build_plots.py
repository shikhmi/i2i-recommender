"""Собрать страницу и PNG из сохранённых выходов Plotly без доступа к Parquet."""

import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parents[1]
URL = "https://shikhmi.github.io/i2i-recommender/"
PAGE = ROOT / "docs/index.html"
MIME = "application/vnd.plotly.v1+json"
SECTIONS = [
    ("Исследование данных", "За 28 дней покупатели совершили 103,2 млн действий. Для анализа будущих контактов использованы пять исторических срезов."),
    ("Отбор кандидатов", "Добавление UserKNN повысило Recall@100 с 0,3420 до 0,3991. Ниже приведены результаты на дне 26 до ранжирования."),
    ("Ранжирование", "При одинаковой сотне кандидатов пять признаков соседей дали прирост NDCG@10 на всех проверенных длинах ансамбля."),
    ("Поиск через ALS", "Лучший вес персонального ALS для Recall@100 равен 1,6, для NDCG@10 — 0,8. Кнопки меняют метрику."),
    ("Признаки ALS", "Сравниваются две модели на одних кандидатах. При 220 деревьях добавление признаков ALS не улучшило NDCG@10."),
    ("Классификация", "При 220 деревьях PairLogit опередил оба варианта Logloss. В финальной модели остался PairLogit."),
]


def collect():
    sections, notebooks, outputs = [], {}, []
    for number, (name, note) in enumerate(SECTIONS, 1):
        key = f'{number:02d}'
        path, = [p for p in (ROOT / 'notebooks').glob(key + '_*.ipynb') if '_backup' not in p.name]
        book = json.loads(path.read_text(encoding='utf-8'))
        notebooks[path] = book
        intro = book['cells'][0]
        title = ''.join(intro['source']).split('\n\n[Интерактивные графики]')[0].rstrip()
        intro['source'] = f'{title}\n\n[Интерактивные графики]({URL}#s{key})'.splitlines(True)
        charts = []
        for cell in book['cells']:
            for output in cell.get('outputs', []):
                data = output.get('data', {})
                if MIME in data:
                    charts.append(data[MIME])
                    outputs.append(data)
        if not charts:
            raise ValueError(f'В {path.name} нет сохранённых графиков')
        sections.append(dict(id=key, name=name, note=note, file=path.name, charts=charts))
    return sections, notebooks, outputs


def build():
    sections, notebooks, outputs = collect()
    template = Path(__file__).with_name('plots.html').read_text(encoding='utf-8')
    payload = json.dumps(sections, ensure_ascii=False).replace('</', '<\\/')
    html = template.replace('/* DATA */', payload).replace('/* PLOTLY */', get_plotlyjs())
    PAGE.write_text(html, encoding='utf-8')

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv('CHROME_BIN'))
        page = browser.new_page(viewport={'width': 1200, 'height': 850})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(PAGE.as_uri())
        page.wait_for_selector('body[data-ready="true"]')
        plots = page.locator('.chart')
        assert plots.count() == len(outputs)
        for i, data in enumerate(outputs):
            # В PNG показываем начальный набор серий. Кнопки остаются в интерактивной версии.
            encoded = plots.nth(i).evaluate("""async chart => {
                const layout = {...chart.layout, updatemenus: [], width: 1000};
                const image = await Plotly.toImage({data:chart.data, layout},
                    {format:'png', width:1000, height:layout.height || 480, scale:1.4});
                return image.split(',')[1];
            }""")
            if len(encoded) < 5000:
                raise ValueError(f'Пустое изображение {i}')
            data['image/png'] = encoded
        for button in page.locator('.updatemenu-button').all():
            button.click()
        assert not errors, errors
        print('Charts:', plots.count(), 'Buttons:', page.locator('.updatemenu-button').count())
        browser.close()

    for path, book in notebooks.items():
        path.write_text(json.dumps(book, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()
