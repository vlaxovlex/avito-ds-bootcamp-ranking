# Avito DS Bootcamp 2027 · Ранжирование объявлений

**NDCG@10 на тесте 0,33845937** по 10 466 выдачам с действиями

Задача состоит в том, чтобы поднять в поиске объявления, по которым покупатель откроет карточку или свяжется с продавцом. Открытие даёт вес 1, контакт даёт вес 3

Основной прогноз рассчитан пакетно и использует в том числе более поздние показы того же дня. Для обработки одной выдачи в реальном времени предусмотрен отдельный режим без соседних поисков. [Описание признаков, обучения и проверки](METHOD.md)

## Запуск с нуля

Понадобятся Python 3.13, доступ к Hugging Face для первой загрузки текстовой модели и около 15 ГБ свободного места для промежуточных файлов. Код проверялся в Windows с 16 ГБ оперативной памяти

Распакуйте исходный архив задания и положите в папку `data` рядом с `run.py` четыре файла организатора

- `train.csv.gz`
- `test.csv.gz`
- `sample_submission.csv`
- `pack_submission.py`

Сохраните исходный порядок строк и сжатие CSV. Данные и обученные веса в репозитории отсутствуют

Из корня проекта в PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py data result --train --cpu
```

Команда строит признаки, обучает модели и формирует оба варианта ответа. Для воспроизведения исходной конфигурации с видеокартой NVIDIA уберите `--cpu`. На CPU и GPU порядок близких кандидатов может немного различаться

## Где найти прогноз

| Файл | Назначение |
|---|---|
| `result/competition/submission.csv` | Основной прогноз с колонками `search_id,item_id,score` |
| `result/competition/submission-top10.txt` | Основной ответ для загрузки на платформу |
| `result/online/submission.csv` | Прогноз без соседних выдач |
| `result/online/submission-top10.txt` | Упакованный вариант без соседних выдач |

При повторном запуске укажите новую папку результата. Если данные и признаки остались прежними, для расчёта по уже обученным моделям выполните

```powershell
.\.venv\Scripts\python.exe run.py data result_repeat --reuse-features
```

## Структура решения

| Этап | Файлы |
|---|---|
| Запуск и параметры | [run.py](run.py), [ensemble.json](ensemble.json) |
| Чтение данных и группировка | [prepare.py](prepare.py), [common.py](common.py) |
| Обучение бустингов и нейросети | [fit2.py](fit2.py), [neural.py](neural.py) |
| Статистика по прошлым дням и повторные показы | [lexprior.py](lexprior.py), [rerank.py](rerank.py), [refine.py](refine.py), [reaction.py](reaction.py) |
| Прогноз, сортировка и упаковка | [predict_batch.py](predict_batch.py), [submit.py](submit.py), [pack.py](pack.py) |
| Оценка качества | [benchmark.py](benchmark.py), [validate.py](validate.py), [isolated.py](isolated.py) |
| Обработка одной выдачи | [serve.py](serve.py) |
