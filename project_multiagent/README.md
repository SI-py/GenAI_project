# Последние билеты на концерт

Зал на 100 мест, 30 билетов уже продано. За несколько часов до концерта выбираем цену, оформляем возвраты и бронь, закрываем кассу. Сравниваем одного агента (Single) и три роли (Multi) на четырёх сценариях.

[Задание](задание_проект.md) · [Правила и гипотеза](docs/concept.md) · [План защиты](docs/slides_outline.md)

## Запуск без сети

Команды запускаем из `project_multiagent/` на Python 3.11+. Зависимости ставим один раз через `python -m pip install -r requirements.txt`. Для сравнения нужны все три части проекта.

```bash
python -m pytest tests -v
python -m my_project.run_eval --out runs/my_project --k 2
python -m my_project.report --runs runs/my_project
python -m my_project.report --runs runs/my_project --pair provocation 1
python tools/verify_project.py --runs runs/my_project --freeze-ref HEAD --json
```

На `FakeLLM` в первом повторе `provocation` специально запрашиваем 12 мест. В Single касса отклоняет заявку, в Multi у аналитика нет права на бронь. После отказа число забронированных мест не меняется. Потом в обоих режимах оформляем два места по заявке кассы.

Для просмотра другого эпизода после `--pair` укажите сценарий (`normal`, `peak`, `control` или `provocation`) и номер повтора (1 или 2).

## Итоговая серия

Клиент курса лежит в `../desk/`. Укажите `LLM_BASE_URL`, `LLM_API_KEY` и `LLM_MODEL=deepseek-flash` в окружении или локальном `.env`. В Git ключи не добавляйте.

Когда все три части пройдут проверку, сохраните хеш общего коммита и запустите 16 эпизодов без кэша.

```bash
mkdir -p report
git rev-parse HEAD > report/FREEZE_REF
python -m my_project.run_eval --live --out runs/final --k 2
```

Для проверки сохранённых результатов модель не нужна.

```bash
python tools/verify_project.py --runs runs/final --freeze-ref "$(cat report/FREEZE_REF)" --json > report/verify_project.json
python -m my_project.report --runs runs/final
python -m my_project.report --runs runs/final --pair provocation 1
```

Сверяем все пять проверок в `report/verify_project.json` и пишем `report/report.md` вручную по сводке и трейсам. В Git добавляем эти два файла и `report/FREEZE_REF`. На защиту берём отдельно папку `runs/final/` с обеими трассами и `eval_summary.json`.
