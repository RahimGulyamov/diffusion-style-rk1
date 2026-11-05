"""Six-page report from actual baseline artifacts; reportlab required."""
import json
import os
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from common import ROOT, read

def main():
    summary,records,manifest,cfg=read('outputs/summary.json'),read('outputs/records.json'),read('data/manifest.json'),read('config.json')
    assert len(records)==25 and summary['test']['n_photos']==20, 'Complete real baseline required'
    font_dir=Path(os.environ.get('REPORT_FONT_DIR','/Users/r.gulyamov/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/poppler/fonts'))
    if not font_dir.exists(): font_dir=Path('/usr/share/fonts/truetype/dejavu')
    pdfmetrics.registerFont(TTFont('DV',str(font_dir/'DejaVuSans.ttf')))
    bold=font_dir/'DejaVuSans-Bold.ttf'
    pdfmetrics.registerFont(TTFont('DV-Bold',str(bold if bold.exists() else font_dir/'DejaVuSans.ttf')))
    pdfmetrics.registerFontFamily('DV',normal='DV',bold='DV-Bold',italic='DV',boldItalic='DV-Bold')
    ink=colors.HexColor('#17233A'); blue=colors.HexColor('#235B8C'); muted=colors.HexColor('#526176')
    styles={
        'title':ParagraphStyle('title',fontName='DV-Bold',fontSize=22,leading=27,textColor=ink,spaceAfter=13),
        'h1':ParagraphStyle('h1',fontName='DV-Bold',fontSize=16,leading=20,textColor=ink,spaceAfter=11),
        'h2':ParagraphStyle('h2',fontName='DV-Bold',fontSize=11,leading=15,textColor=blue,spaceBefore=10,spaceAfter=5),
        'p':ParagraphStyle('p',fontName='DV',fontSize=10.1,leading=14.2,textColor=ink,spaceAfter=7),
        'small':ParagraphStyle('small',fontName='DV',fontSize=8.3,leading=11.2,textColor=muted,spaceAfter=5),
        'cell':ParagraphStyle('cell',fontName='DV',fontSize=8.8,leading=11.5,textColor=ink),
        'caption':ParagraphStyle('caption',fontName='DV',fontSize=8.2,leading=10.4,textColor=muted,spaceAfter=5),
    }
    story=[]
    def p(text,style='p'): story.append(Paragraph(text,styles[style]))
    def table(rows,widths=None):
        converted=[[Paragraph(escape(str(v)),styles['cell']) for v in row] for row in rows]
        t=Table(converted,colWidths=widths or [160,343],hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E8F0F7')),('VALIGN',(0,0),(-1,-1),'TOP'),
            ('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#94AEC3')),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#D8E0E9')),
            ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.extend([t,Spacer(1,7)])
    def page(): story.append(PageBreak())
    def metric(split,key): return f"{summary[split][key]['mean']:.3f}"
    env=read('outputs/environment.json')

    p('Диффузионные методы<br/>переноса стиля','title')
    p('Промежуточный отчёт. Этап 1 · 5 ноября 2026','small')
    p('Гулямов Рахим. Код и текст подготовлены с помощью ИИ; результаты получены запуском опубликованного кода.','small')
    p('1. Задача и границы исследования','h2')
    p('Нужно стилизовать фотографию под импрессионистскую живопись, сохранив расположение основных объектов и содержание сцены. Сравниваются два источника стилевого условия: обучаемая LoRA и готовый IP-Adapter. Пространственное условие общее - карта Canny исходного фото, подаваемая в ControlNet.')
    p('На этапе 1 подготовлены данные и воспроизведён IP-Adapter + ControlNet на 25 фотографиях. Обучение LoRA и подбор параметров относятся к этапу 2. База - SD 1.5, 512×512, batch 1. Фактический запуск: '+escape(env['gpu'])+', '+env['device'].upper()+', FP16. '+('Доступно 24 ГБ общей памяти. ' if env['device']=='mps' else '')+'План обучения - T4 16 ГБ; бюджет до 2 часов на ранг. Жёсткого требования реального времени нет; время инференса измеряется отдельно.')
    p('2. Как устроены методы','h2')
    p('<b>LoRA.</b> В замороженный линейный слой добавляется низкоранговая поправка: W_eff = W_0 + λ_L(s) · (α/r) · BA. Матрицы A размера r×d_in и B размера d_out×r обучаются на картинах одного стиля; r задаёт ёмкость и число параметров r(d_in+d_out). Коэффициент λ_L управляет влиянием уже обученного адаптера, а α/r - его внутренняя нормировка [1]. В проекте планируется LoRA только в attention-проекциях UNet.')
    p('<b>IP-Adapter.</b> Замороженный image encoder извлекает признаки reference-картины. В UNet работает отдельный image cross-attention: h = Attn_text + λ_I(s) · Attn_image. Текстовый и визуальный пути разделены. λ_I не является вероятностью смеси и при значении 1 не выключает текст. Выбран обычный SD 1.5 IP-Adapter с глобальным OpenCLIP ViT-H/14 embedding; на наших картинах он не дообучается [2, 5, 8].')
    p('<b>ControlNet.</b> Обученная ветвь пространственного условия передаёт residual features в UNet, направляя денойзинг по контурам. Canny не задаёт цвета и фактуру; слишком сильное структурное условие может ограничить живописную свободу. В обоих методах используется один и тот же замороженный ControlNet Canny, вес 1.0 на всех шагах [3, 9].')
    p('<b>Гипотезы.</b> Больший ранг расширяет выразительность, но повышает риск переобучения. Больший стилевой вес может улучшать мазки ценой содержания. Усиление стиля к концу денойзинга может лучше сохранять композицию. Это проверяемые предположения, а не выводы этапа 1.','small')
    page()

    p('3. Данные и единый пайплайн','h1')
    p('Стилевой корпус: первые 50 строк huggan/wikiart с меткой Impressionism и авторами из фиксированного списка исторических импрессионистов. В него входят Моне, Ренуар, Дега и другие; это поднабор художественного направления, а не одного автора. После отбора по порядку строк: 40 train, 5 style-dev, 5 reference. Точная принадлежность, авторы и SHA-256 опубликованы в manifest [11].')
    p('Фотографии: первые 25 изображений COCO val2017 с license_id=4 (Attribution) по порядку metadata-зеркала phiyodr/coco2017. Первые 5 - photo-dev, следующие 20 - test. Для каждой фотографии взята первая подпись COCO, без ручного подбора под результат. Все входы: RGB, центральный квадратный crop, Lanczos resize 512×512. Хеши всех 75 изображений различны [12].')
    p('<b>Права.</b> WikiArt-карточка отмечена unknown: свободная лицензия на все репродукции не предполагается, полный набор картин в публичный репозиторий не включён. У фото COCO собственные Flickr-лицензии; CC BY 4.0 аннотаций не заменяет лицензии фото. Ссылки на оригиналы и license_id сохранены. Базовые веса также не распространяются в проекте.','small')
    table([['Компонент','Точные веса и назначение'],
           ['SD 1.5 [7]','stable-diffusion-v1-5/stable-diffusion-v1-5; CreativeML OpenRAIL-M. Совместимая база 512 px.'],
           ['ControlNet [9]','lllyasviel/control_v11p_sd15_canny; CreativeML OpenRAIL-M. Общая пространственная ветвь.'],
           ['IP-Adapter [8]','h94/IP-Adapter, models/ip-adapter_sd15.safetensors; Apache-2.0 по карточке. Encoder из models/image_encoder.'],
           ['DINO [10]','facebook/dino-vits16; Apache-2.0. Независимые признаки для оценки содержания.']])
    p('Ветви сравнения','h2')
    p('<b>Общее:</b> фото → Canny → ControlNet; подпись + стилевой дескриптор → text encoder; сохранённый шум → DDIM / UNet → VAE decoder → результат. Исходное фото не используется как начальный VAE latent: это генерация из шума со структурным условием, а не img2img.')
    p('<b>Baseline:</b> reference-картина → image encoder → IP-Adapter attention внутри UNet. <b>LoRA:</b> image-ветвь отсутствует, в UNet добавлены обученные LoRA-матрицы. ControlNet не переобучается. Совместное включение IP и LoRA не является основным сравнением.')
    p('Reference зафиксирована до test: первая картина Моне в reference-split, row_idx=' + str(next(r for r in manifest['style_images'] if r['split']=='reference' and r['artist']=='claude-monet')['row_idx']) + '. Она не входит в будущий LoRA-train. Prompt = первая COCO caption + ", impressionist painting, visible brushstrokes"; он одинаков для обоих методов. Negative prompt: "low quality, blurry, deformed, text, watermark". IP видит одну reference, LoRA будет видеть 40 картин: бюджет стилевых примеров не равен, это ограничение сравнения.')
    reference_row=next(r for r in manifest['style_images'] if r['split']=='reference' and r['artist']=='claude-monet')
    ref_table=Table([[Image(str(ROOT/'data'/reference_row['path']),width=66,height=66),Paragraph('Стилевой reference: Клод Моне, WikiArt row 198 [11]. Показан подготовленный crop. Полный источник и SHA-256 сохранены в manifest; изображение не входит в LoRA-train.',styles['caption'])]],colWidths=[78,425])
    ref_table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),8)]))
    story.append(ref_table)
    page()

    p('4. Воспроизведение baseline','h1')
    table([['Параметр','Фактическая настройка'],['Sampler / steps / CFG','DDIM / 30 / 7.5; eta=0'],['ControlNet / Canny','1.0 на всём денойзинге; Canny grayscale 100/200'],['IP scale / seed','0.6 постоянно; seed 17, сохранён массив шума float32'],['Условия','512×512; FP16; batch 1; SDPA attention, VAE slicing'],['Среда','PyTorch 2.6.0; Diffusers 0.35.1; Transformers 4.49.0; '+env['device'].upper()]])
    rows=[['Выборка','N фото','Edge F1 ↑','DINO cosine ↑','Время, с/фото']]
    for split,label in [('dev','Dev'),('test','Test')]: rows.append([label,summary[split]['n_photos'],metric(split,'edge_f1'),metric(split,'dino_cosine'),f"{summary[split]['seconds']['mean']:.1f}"])
    table(rows,[75,55,105,125,143])
    blocked=sum(bool(r['nsfw_detected']) for r in records)
    if blocked:
        p(f'Штатный safety checker заменил {blocked} результат(а) чёрным изображением: dev={summary["dev"]["safety_filtered_outputs"]}, test={summary["test"]["safety_filtered_outputs"]}. Эти случаи сохранены и включены в метрики, без исключения из знаменателя; содержание исходных сцен этим флагом не устанавливается.','caption')
    p('Каждое фото сгенерировано один раз (seed 17). Интервалы, протокол и ограничения метрик приведены на следующей странице. Время - полный вызов pipeline после прогрева и синхронизации, включая обработку reference и декодирование; скачивание и загрузка моделей исключены.','caption')
    test_records=[r for r in records if r['split']=='test'][:2]
    photos={r['image_id']:r for r in manifest['photos']}
    grid=[[Paragraph(x,styles['caption']) for x in ['Исходное фото','Canny','Результат IP + ControlNet']]]
    for r in test_records:
        grid.append([Image(str(ROOT/'data'/photos[r['image_id']]['path']),width=153,height=153),
                     Image(str(ROOT/'outputs/canny'/f"{r['image_id']:012d}.png"),width=153,height=153),
                     Image(str(ROOT/r['output']),width=153,height=153)])
    t=Table(grid,colWidths=[167.7]*3)
    t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    story.append(t)
    p('Показаны первые две test-фотографии по manifest, без отбора удачных случаев. Все 25 результатов, карты контуров, конфигурация, промпты, шумы и сырые метрики сохранены в outputs/.','caption')
    page()

    p('5. Метрики и протокол оценки','h1')
    p('<b>Композиция.</b> На исходном и полученном изображении считается одинаковый Canny (100/200). Precision - доля контуров результата в пределах 2 px от исходных; recall - доля исходных контуров рядом с контурами результата. Для поиска соседства используется квадрат 5×5. F1 = 2PR/(P+R). Если обе карты пусты, F1=1, если только одна - 0. Допуск смягчает небольшие сдвиги; дополнительные мазки могут снижать precision.')
    p('<b>Содержание.</b> DINO ViT-S/16: штатный processor до 224 px, CLS последнего слоя, L2-нормализация. Метрика - косинус признаков исходного фото и результата. Модель не обучается на нашем наборе. Изменение стиля тоже меняет признаки, а высокое сходство не гарантирует сохранение мелких объектов [4, 10].')
    p('<b>Стиль.</b> На этапе 1 проведён качественный просмотр сохранённых изображений; численные экспертные оценки не заявляются. Для этапа 2 предусмотрена слепая оценка двумя людьми по шкале 1-5: от отсутствия узнаваемого стиля до устойчивых характерных палитры, мазков и фактуры. Оценщики видят фото, панель из пяти reference-картин и анонимные перемешанные результаты. Отдельно отмечают исчезнувшие объекты и перенос сюжета reference.')
    p('В галерее заметна общая сине-фиолетовая палитра reference и живописная фактура. При этом стилизация неоднородна: например, лицо ребёнка на фото 321214 остаётся более фотографическим, чем фон. Передача палитры сама по себе не доказывает полноценного воспроизведения стиля.','small')
    t=summary['test']
    rows=[['Test, 20 независимых фото','Среднее','SD между фото','95% bootstrap CI']]
    for key,label in [('edge_f1','Edge F1'),('dino_cosine','DINO cosine')]:
        v=t[key];lo,hi=v['ci95_photo_bootstrap']
        rows.append([label,f"{v['mean']:.3f}",f"{v['std_between_photos']:.3f}",f'[{lo:.3f}; {hi:.3f}]'])
    table(rows,[180,75,105,143])
    p('Интервалы рассчитаны bootstrap по фотографиям: 2000 повторов, seed 42. В текущем baseline один генеративный seed, поэтому эти CI описывают разброс по 20 фото, но не устойчивость к случайному шуму. Сравнения с LoRA пока нет; значимость улучшения не оценивается.')
    p('Как обеспечивается сопоставимость','h2')
    p('Для этапа 2: те же 20 test-фото, prompts, Canny, reference, scheduler и 3 seed (17/29/43). Шумы создаются на CPU и сохраняются как массивы; для каждой пары методов используются одинаковые значения. На каждом фото сначала усредняются 3 результата, затем считаются средние и парные bootstrap-интервалы по фото. 60 outputs не считаются 60 независимыми сценами.')
    p('Подбор выполняется только на 5 photo-dev и 5 style-dev; test не используется для выбора ранга, веса или расписания. Перенос на CUDA требует пересчитать сравниваемые методы на одном устройстве: совпадение noise не гарантирует битовую идентичность MPS/CUDA. Фиксируются commit SHA весов, pip freeze, конфигурация scheduler и хеши данных/результатов.')
    p('Успех этапа 1','h2')
    p('Baseline выполнен на всей подготовленной выборке; сохранены 25 PNG, включая срабатывания фильтра, и воспроизводимый протокол. За отправную точку этапа 2 приняты IP scale=0.6, ControlNet=1.0, 30 шагов DDIM. Числа характеризуют этот малый поднабор с одним reference и не являются оценкой качества переноса стиля вообще.')
    page()

    p('6. План экспериментов и обучения','h1')
    p('Сравнение организовано последовательно, чтобы не запускать полный декартов продукт параметров. Основной ресурс тратится на ранги и стилевые веса; ControlNet, промпты и sampler остаются фиксированы. Подробный протокол и правило выбора приведены в EXPERIMENT_PLAN.md.')
    table([['Опыт','Конфигурации / объём генераций'],['Постоянные веса','LoRA: r=4/8/16 × λ=0.4/0.8/1.2; IP: λ=0.3/0.6/0.9. 12 × 5 dev × 3 seed = 180.'],['Расписания','Для выбранных на dev LoRA и IP: рост и спад с тем же средним весом. 2 × 2 × 5 × 3 = 60 новых.'],['Контроль на dev','SD + ControlNet без стилевого адаптера: 5 × 3 = 15. Стилевой текст тот же.'],['Финальный test','Лучшие constant и dynamic для каждого метода + ControlNet-only: 5 × 20 × 3 = 300.']])
    p('Итого 555 генераций этапа 2 без дополнительных ablation. Постоянные конфигурации не дублируются в блоке расписаний. Если точная конфигурация совпадает, результаты можно переиспользовать; при смене backend baseline пересчитывается.')
    p('Расписания коэффициентов','h2')
    p('Пусть s=k/(N-1), где k=0 - первый шаг при высоком шуме, N=30. При среднем весе m сравниваются constant=m, rising=m(0.5+s), falling=m(1.5-s). Среднее значение одинаково. Начальный коэффициент выставляется до вызова pipeline; callback_on_step_end шага k задаёт вес для k+1 [6]. Фактический список 30 весов сохраняется. Для LoRA нельзя заранее слить поправку с базовыми весами, если её влияние меняется во времени.')
    p('Схема обучения LoRA - план этапа 2','h2')
    p('Обучаются только A/B в to_q, to_k, to_v, to_out.0 UNet. Для r=4/8/16 установить α=r, чтобы сравнение не меняло нормировку. VAE, text encoder и базовый UNet заморожены; IP и ControlNet в обучение не входят. Batch 1, accumulation 4, FP16, gradient checkpointing, AdamW, LR=10^-4, warmup 50, max grad norm 1. По 750 optimizer updates на ранг, один training seed=42; диагностические checkpoints 250/500/750. Это около 75 проходов по 40 train-картинам, поэтому переобучение - существенный риск.')
    p('Перед обучением добавить короткие проверенные подписи содержания картин и общий стилевой дескриптор. Loss - MSE предсказания шума на случайном diffusion timestep; style-dev используется для диагностики, не test. Проверить ненулевые градиенты LoRA, неизменность frozen weights и загрузку сохранённого адаптера новым процессом. Основное сравнение рангов - на одном шаге 750.')
    p('<b>Критерий успеха.</b> На test прирост среднего style score ≥0.5/5 при снижении Edge F1 и DINO не более 0.03 абсолютной единицы относительно IP baseline. Пороги рабочие, заранее заданные. Показать парные дельты и CI; если CI включает 0, доказанное улучшение не заявлять. Если пороги несовместимы, представить компромисс качества и содержания.')
    page()

    p('7. Этап 2, риски и воспроизведение','h1')
    table([['Следующий шаг','Ожидаемый проверяемый результат'],['1. Подготовить обучение','Проверенные подписи 40 train-картин; 3 LoRA одинакового бюджета; логи и сохранённые checkpoints.'],['2. Выбрать на dev','Постоянные веса, затем расписания; таблица Edge F1 / DINO / style score / время.'],['3. Зафиксировать финал','Список конфигураций до просмотра test; 20 фото × 3 seed; слепые оценки и парные CI.'],['4. Объяснить компромиссы','Удачные и неудачные примеры; зависимость стиля от ранга/веса; стоимость обучения и инференса отдельно.']])
    p('Реалистичное ожидание - получить кривую компромисса: более выраженный стиль может ухудшать содержание и границы. Победа LoRA заранее не предполагается. Риски: неоднородность WikiArt-меток, всего 40 train-картин, переобучение, перенос содержимого reference, сдвиг домена DINO и ограниченность Canny. Один reference и один training seed ограничивают обобщение; дополнительные reference-ablation планировать отдельно от основного бюджета.')
    p('Воспроизведение и артефакты','h2')
    p('Репозиторий: <link href="https://github.com/RahimGulyamov/diffusion-style-rk1" color="#235B8C">github.com/RahimGulyamov/diffusion-style-rk1</link>. Запуск: установить requirements.txt; выполнить prepare_data.py → download_models.py → baseline.py → evaluate.py → validate_artifacts.py. Colab notebook содержит тот же код. Папка outputs хранит records, metrics, summary, config, scheduler, версии, явные noise и PNG; data/manifest.json связывает результаты с источниками.')
    p('Публичный код не содержит полных моделей и корпуса картин. Для скачивания нужны сеть и примерно 6 ГБ; локальный архив сдачи включает подготовленные данные и результаты. Проверка целостности не заменяет повторный GPU-запуск. На MPS driver-allocated memory в конце вызова не является пиком GPU-памяти; сравнивать её с CUDA peak allocated некорректно.','small')
    p('Источники','h2')
    refs=[
        ('1','Hu et al. LoRA (2021)','https://arxiv.org/abs/2106.09685'),
        ('2','Ye et al. IP-Adapter (2023)','https://arxiv.org/abs/2308.06721'),
        ('3','Zhang et al. ControlNet (2023)','https://arxiv.org/abs/2302.05543'),
        ('4','Caron et al. DINO (2021)','https://arxiv.org/abs/2104.14294'),
        ('5','Diffusers 0.35.1: IP-Adapter','https://huggingface.co/docs/diffusers/v0.35.1/using-diffusers/ip_adapter'),
        ('6','Diffusers 0.35.1: ControlNet pipeline / callbacks','https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/controlnet/pipeline_controlnet.py'),
        ('7','SD 1.5: карточка модели и лицензия','https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5'),
        ('8','IP-Adapter: веса и image encoder','https://huggingface.co/h94/IP-Adapter'),
        ('9','ControlNet v1.1 Canny SD 1.5','https://huggingface.co/lllyasviel/control_v11p_sd15_canny'),
        ('10','DINO ViT-S/16: карточка модели','https://huggingface.co/facebook/dino-vits16'),
        ('11','WikiArt: данные, авторы, метки и статус лицензии','https://huggingface.co/datasets/huggan/wikiart'),
        ('12','COCO: условия; metadata phiyodr/coco2017','https://cocodataset.org/#termsofuse')]
    for num,label,url in refs: p(f'[{num}] <link href="{escape(url)}" color="#235B8C">{escape(label)}</link>.','small')
    p('Карточки и документация проверены 05.11.2026. Полные URL, лицензии и ограничения собраны в SOURCES.md; commit SHA - в model_revisions.json.','small')
    out=ROOT/'output/pdf/REPORT.pdf';out.parent.mkdir(parents=True,exist_ok=True)
    def footer(c,doc):
        c.setStrokeColor(colors.HexColor('#CAD5E2'));c.line(46,39,549,39)
        c.setFont('DV',8);c.setFillColor(muted);c.drawString(46,26,'РК1 · Перенос стиля · SD 1.5 / IP-Adapter / ControlNet')
        c.drawRightString(549,26,f'{doc.page} / 6')
    doc=SimpleDocTemplate(str(out),pagesize=(595.28,841.89),leftMargin=46,rightMargin=46,topMargin=43,bottomMargin=52,
        title='Диффузионные методы переноса стиля - этап 1',author='Гулямов Рахим')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(out)

if __name__=='__main__':main()
