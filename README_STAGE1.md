# РК1: диффузионные методы переноса стиля

> Архив первого этапа от 5 ноября. В декабре сервер WikiArt изменил лимит API.
> Для нового запуска и точного восстановления входов используйте [актуальную инструкцию](README.md).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RahimGulyamov/diffusion-style-rk1/blob/main/diffusion_style_colab.ipynb)

Автор: Гулямов Рахим. Подготовлено с помощью ИИ.

SD 1.5 + ControlNet Canny + IP-Adapter. Этап 1: постановка задачи, подготовка данных,
воспроизведение baseline и план последующего сравнения со стилевой LoRA.
Обучение LoRA в этом этапе не выполняется.

**Реальный запуск 05.11.2026 на Apple M4 Pro / MPS.** На 20 test-фото:
Edge F1 = **0.745**, DINO cosine = **0.585**, среднее время = **18.5 с/фото**.
95% CI по фото: [0.643; 0.823] и [0.497; 0.654] соответственно.
Один seed 17; это не оценка разброса по случайному шуму.
Всего 25 запусков: 5 dev + 20 test. Safety checker вернул чёрные изображения
в двух случаях (1 dev + 1 test); они сохранены и включены в метрики.
Сравнение с LoRA пока не проводилось.

## Материалы

- [Промежуточный отчёт, PDF 6 страниц](output/pdf/REPORT.pdf).
- [План экспериментов этапа 2](EXPERIMENT_PLAN.md).
- [Пояснения к коду и подготовка к защите](DEFENSE.md).
- [Источники, модели и лицензии](SOURCES.md).
- [Manifest данных](data/manifest.json), [точные SHA моделей](outputs/model_revisions.json).
- [Сырые метрики](outputs/metrics.csv), [сводка и bootstrap CI](outputs/summary.json),
  [протокол генерации](outputs/records.json), [результаты PNG](outputs/images/).
- [Общая галерея всех 25 outputs](outputs/gallery.jpg).

## Повтор baseline в Colab

1. Откройте notebook по кнопке выше или загрузите `diffusion_style_colab.ipynb` в Colab.
2. Runtime → Change runtime type → T4 GPU. Затем Run all.
3. Дождитесь подготовки 75 картинок, загрузки около 6 ГБ весов и 25 генераций.
4. Последняя ячейка создаёт PDF из результатов текущего запуска и скачивает ZIP без полных весов.
   Сохраните также notebook с выводами через File → Download → Download .ipynb.

Ноутбук самодостаточен: исходники, config, data manifest и model lock встроены в него.
Токены Hugging Face / платные API / Google Drive не нужны. Используются общедоступные репозитории.
Если T4 не выделен, скрипт остановится: CPU-запуск этого эксперимента не предусмотрен.
Стоимость/доступность GPU зависит от вашего сеанса; платная подписка автоматически не подключается.

## Локальный запуск

Python 3.10-3.12, CUDA GPU либо Apple Silicon/MPS. Реальный первый запуск выполнен
на M4 Pro с 24 ГБ общей памяти. Для окружения/весов/результатов желательно 12 ГБ свободного диска.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_data.py
python validate_artifacts.py --data-only
python download_models.py
python baseline.py
python evaluate.py
python validate_artifacts.py
```

Для сборки PDF дополнительно нужны ReportLab и шрифт DejaVu Sans
(на Linux обычно `/usr/share/fonts/truetype/dejavu`; свой каталог можно передать через REPORT_FONT_DIR).

```bash
python -m pip install reportlab==4.4.3
python build_report.py
```

Внутри sandbox на macOS PyTorch может не видеть Metal: запускайте в обычном терминале.
Сравнивать методы нужно на одном устройстве: MPS и CUDA не гарантируют одинаковые пиксели.
Полные модели не входят в Git; скачиваются только нужные safetensors-варианты.

## Данные

WikiArt: 50 картин с меткой Impressionism и авторами из фиксированного исторического списка;
40 train / 5 style-dev / 5 reference. Отбор по возрастанию row index.
Для IP фиксирована первая картина Моне в reference, row 198, до просмотра test.
Первоначальный probe с другим reference включал лишь 2 dev-фото и не входит в итог;
решение записано в `outputs/reference_selection.json`.

COCO val2017: 25 фото с license_id=4 (Attribution); 5 photo-dev / 20 test.
Prompt - первая caption COCO + общий стилевой дескриптор. RGB, center square crop, Lanczos 512×512.
Источники, Flickr URL, license_id и SHA-256 сохранены в manifest.
WikiArt-карточка имеет лицензию unknown: полный корпус картин не публикуется в Git.
Исторический автор сам по себе не доказывает свободную лицензию репродукции.

При повторной подготовке программа сверяет новый manifest с сохранённым и останавливается
при изменении данных/разбиения. Повреждённые локальные файлы выявляются SHA-проверкой.
Переотбор test после просмотра результатов не допускается.

## Фиксированная конфигурация и оценка

512×512, DDIM 30 шагов, eta=0, CFG=7.5, Canny 100/200, ControlNet=1.0, IP=0.6, seed=17.
Reference: WikiArt Monet row 198. Матрица шума float32 создаётся на CPU и сохраняется в `.npy`.
Pipeline стартует со случайного latent; исходное фото передаётся только как Canny в ControlNet.

Edge F1: контуры исходного/результата с допуском 2 px. DINO: cosine L2-normalized
CLS `facebook/dino-vits16`, штатный processor 224 px. Стиль проверяется визуально;
слепые численные оценки людей запланированы на этап 2, не выдаются за уже выполненные.
Bootstrap CI по фото, 2000 повторов, seed 42. Этап 1 содержит один генеративный seed;
его интервалы не оценивают устойчивость к шуму.

`baseline.py` сохраняет каждый результат сразу и продолжает прерванный запуск.
Если вы клонировали репозиторий с готовыми `outputs/records.json`, готовые изображения
будут пропущены. Для полного независимого повторения удобнее Colab: его стартовый
payload содержит только model lock и запускает все 25 генераций заново. Локальная
альтернатива: перенести прежний outputs в отдельную папку, создать пустой outputs
и скопировать в него прежний `model_revisions.json`, затем повторить запуск.
Смешивание разных config или данных в одной папке outputs блокируется fingerprint-проверкой.
Чтобы провести новую конфигурацию, используйте отдельную копию проекта с новым outputs.
Время измеряется после прогрева и синхронизации; скачивание/загрузка исключены.
MPS driver-allocated memory в конце вызова не считается пиком GPU-памяти.
Штатный safety checker оставлен включённым. При срабатывании его чёрный output сохраняется
и остаётся в знаменателе метрик; число таких случаев явно отмечается в сводке и PDF.

## Карта кода

| Файл | Назначение |
|---|---|
| prepare_data.py | Детерминированный отбор, загрузка, crop/resize, manifest |
| download_models.py | Точные ревизии и минимальная загрузка весов |
| baseline.py | SD + ControlNet + IP, явные шумы, PNG и протокол |
| evaluate.py | Canny F1, DINO, средние, CI и CSV |
| validate_artifacts.py | Полнота и целостность данных/результатов |
| build_report.py | Шестистраничный PDF только из реальных результатов |
| tools/make_notebook.py | Пересборка самодостаточного Colab |

В stage 2 IP и LoRA сравниваются в отдельных ветвях при общей базе и ControlNet.
Подробно: ранги/веса, обучение только LoRA, расписания, 3 seed и правило успеха
в `EXPERIMENT_PLAN.md`. Результаты LoRA и превосходство одного метода здесь не заявляются.
