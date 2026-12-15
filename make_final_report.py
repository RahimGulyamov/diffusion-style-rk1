"""Generate the final Russian paper from the preserved data, measured scores and review.
Install ReportLab and Pillow. Set REPORT_FONTS to a directory with Ubuntu-R, -M, -B, UbuntuMono-R TTF.
"""
import csv
import io
import json
import os
import sys
import math
from functools import lru_cache
from pathlib import Path
from statistics import mean, median
from PIL import Image
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from common import ROOT, read, sha
from final_protocol import ARMS, TEST, DEV, MAIN, SEED_IDS, PHOTOS

REPO="https://github.com/RahimGulyamov/diffusion-style-rk1"
BASE=REPO+"/blob/main/"
F=ROOT/"final"
ART=read("data/manifest.json")["style_images"]
REF=[p for p in ART if p["split"]=="reference"]
PH={r["image_id"]:r for r in PHOTOS}
NAMES={"ip_06":"IP-Adapter 0,6","r8_08":"LoRA r8 0,8","control":"Без адаптера",
       "r8_up":"LoRA r8, рост","ip_up":"IP-Adapter, рост"}
W,H=A4
L=42
R=W-L
U=R-L
INK="#182E39"
INK2="#294451"
MUTE="#476270"
TEAL="#00685E"
RUST="#A14324"
LINE="#BCCECE"
PALE="#EBF4F1"
WARM="#FBF0E7"
WHITE="#FFFFFF"
SHEET="#F5F7F6"
PAGES=15
fontdir=Path(os.environ.get("REPORT_FONTS",Path(sys.executable).resolve().parents[2]/"native/poppler/poppler/fonts"))
for alias,name in {"b":"Ubuntu-B","m":"Ubuntu-M","r":"Ubuntu-R","mono":"UbuntuMono-R"}.items():
    pdfmetrics.registerFont(TTFont(alias,str(fontdir/(name+".ttf"))))
os.chdir(ROOT)


def fmt(v,n=3,sign=False):
    if abs(v)<.5*10**-n:
        v=0.
    return (f"{v:+.{n}f}" if sign else f"{v:.{n}f}").replace(".",",")


def width(t,font,size):
    return pdfmetrics.stringWidth(str(t),font,size)


def lab(x,y,t,s=10,f="r",color=INK,a="l",limit=None):
    t=str(t)
    w=width(t,f,s)
    if limit and w>limit+.15:
        raise ValueError((page,round(y),round(w),round(limit),t))
    left=x-(w if a=="r" else .5*w if a=="c" else 0.)
    assert left>=L-1.5 and left+w<=R+1.5 and y+s<H-12,(page,x,y,t)
    pdf.setFillColor(HexColor(color))
    pdf.setFont(f,s)
    pdf.drawString(left,H-y-.805*s,t)
    return w


def rule(x,y,x2=None,y2=None,c=LINE,th=.58):
    if x2 is None:x2=R
    if y2 is None:y2=y
    pdf.setStrokeColor(HexColor(c))
    pdf.setLineWidth(th)
    pdf.line(x,H-y,x2,H-y2)


def shade(x,y,w,h,c):
    pdf.setFillColor(HexColor(c))
    pdf.rect(x,H-y-h,w,h,stroke=0,fill=1)


def point(x,y,r,c):
    pdf.setFillColor(HexColor(c))
    pdf.circle(x,H-y,r,stroke=0,fill=1)


def lines(t,w,f,s):
    for part in t.split("\n"):
        cur=""
        for word in part.split(" "):
            trial=(cur+" "+word).strip()
            if width(trial,f,s)>w and cur:
                yield cur
                cur=word
            else:
                cur=trial
        if cur:yield cur


def para(y,t,x=L,w=U,s=11,lead=15.6,f="r",color=INK,until=786):
    for row in lines(t,w,f,s):
        lab(x,y,row,s,f,color,limit=w)
        y+=lead
    if y>until+.3:
        raise ValueError(("paragraph overflow",page,round(y,1),until,t[:54]))
    return y


def note(y,t,**kwargs):
    return para(y,t,s=9.5,lead=13.2,color=MUTE,**kwargs)


def sub(y,t,x=L,w=U):
    lab(x,y,t,14,"b",INK,limit=w)
    return y+23


def tag(y,t,x=L,c=TEAL):
    lab(x,y,t,9.35,"b",c)
    return y+16


def link(x,y,t,url,s=10.3,w=U,f="m"):
    a=lab(x,y,t,s,f,TEAL,limit=w)
    rule(x,y+s+1.6,x+a,c="#7AABA1",th=.5)
    pdf.linkURL(url,(x,H-y-s-2,x+a,H-y+2),relative=0,thickness=0)


def head(num,section,title,desc=None):
    global page
    page=num
    pdf.bookmarkPage("p"+str(num))
    pdf.addOutlineEntry(title,"p"+str(num))
    lab(L,26,"ГЕНЕРАТИВНЫЕ МОДЕЛИ    /    ИТОГОВЫЙ ПРОЕКТ",8.55,"b",TEAL)
    lab(R,26,section.upper(),8.55,"b",MUTE,"r")
    rule(L,45,c=TEAL,th=1.05)
    if num>1:
        size=min(24.5,24.5*U/width(title,"b",24.5))
        assert size>20
        lab(L,61,title,size,"b")
        if desc:para(99,desc,s=11.55,lead=16.2,color=INK2,until=149)
    rule(L,800)
    lab(L,810,"Рахим Гулямов    /    Перенос стиля    /    15.12.2026",8.6,"m",MUTE)
    lab(R,809,f"{num:02d}   /   {PAGES}",9.1,"b",TEAL,"r")


def table(y,widths,headings,rows,h=24,left=(0,),bold=(),special=(),size=10.2,hs=9.3):
    assert len(widths)==len(headings)
    widths=[v*U/sum(widths) for v in widths]
    for j,row in enumerate([headings]+list(rows)):
        assert len(row)==len(widths)
        color=WHITE if j==0 else INK
        if j==0:shade(L,y,U,h,INK2)
        elif j-1 in special:shade(L,y,U,h,PALE)
        elif j%2==0:shade(L,y,U,h,SHEET)
        x=L
        for k,(v,w) in enumerate(zip(row,widths)):
            s=hs if not j else size
            ff="m" if j==0 or k==0 else "b" if k in bold else "r"
            lab(x+7 if k in left else x+w-7,y+(h-s)/2-.1,v,s,ff,color,"l" if k in left else "r",w-13.7)
            x+=w
        y+=h
        if j:rule(L,y,c=LINE,th=.4)
    return y


@lru_cache(None)
def imgsource(p):
    im=Image.open(p).convert("RGB")
    im.thumbnail((512,512))
    buf=io.BytesIO()
    im.save(buf,"JPEG",quality=91,subsampling=0,optimize=True)
    buf.seek(0)
    return ImageReader(buf)


def photo(i):
    return ROOT/"data"/PH[i]["path"]


def picture(i):
    return ROOT/"data"/next(r for r in ART if r["row_idx"]==i)["path"]


def canny(i):
    return ROOT/"outputs/canny"/f"{i:012d}.png"


def result(i,t,s=17):
    return F/"runs"/t/f"{i:012d}_{s}.png"


def imageblock(x,y,p,w):
    reader=imgsource(p) if p.parent.name!="canny" else ImageReader(str(p))
    pdf.drawImage(reader,x,H-y-w,width=w,height=w)
    if p.parent.name=="coco":
        url=PH[int(p.stem)]["source"]
        pdf.linkURL(url,(x,H-y-w,x+w,H-y),relative=0,thickness=0)


def strip(y,paths,labels,gap=8,colors=(),metas=(),font=9.85):
    w=(U-(len(paths)-1)*gap)/len(paths)
    for j,(p,t) in enumerate(zip(paths,labels)):
        xx=L+j*(w+gap)
        imageblock(xx,y,p,w)
        lab(xx,y+w+6,t,font,"m",colors[j] if colors else INK2,limit=w)
        if metas:
            lab(xx,y+w+20,metas[j],8.95,"r",MUTE,limit=w)
    return y+w+(38 if metas else 25)


def source_page():
    head(2,"Данные","Один стиль, восемь художников",
         "Цель эксперимента состоит в том, чтобы сохранить объекты и их расположение на фото, но передать свет, цвет и дробную фактуру импрессионистской живописи.")
    sub(151,"Как отобраны примеры")
    table(177,[124,60,326],["Источник","Число","Назначение"],[
        ["WikiArt, обучение","40","По шесть предъявлений каждой картины для каждого ранга"],
        ["WikiArt, проверка","5","Отдельная проверка предсказания шума у U-Net"],
        ["WikiArt, образцы","5","Панель оценки стиля. Одна работа Моне подана в IP-Adapter"],
        ["COCO, dev","5","Проверка всех 17 конфигураций на одних и тех же фото"],
        ["COCO, test","20","Основное сравнение на отдельных сценах"]],left=(0,2),h=22.5,size=9.9)
    para(328,"Взяты первые 50 работ с меткой Impressionism из списка допустимых авторов в WikiArt [7]. В обучении представлены Ренуар (10), Моне (8), Дега (6), Хассам (5), Сезанн, Писсарро и Сарджент (по 3), Буден (2). Для каждого сюжета составлена короткая подпись на английском.",until=401)
    tag(408,"ПЯТЬ ОТЛОЖЕННЫХ ОБРАЗЦОВ СТИЛЯ")
    strip(428,[picture(p["row_idx"]) for p in REF],
          ["Ренуар 195","Моне 198 · IP","Моне 216","Писсарро 220","Моне 228"],gap=6,
          colors=[MUTE,RUST,MUTE,MUTE,MUTE],font=9.35)
    para(562,"После двух проб на dev с работой Ренуара для IP-Adapter выбрана первая по индексу работа Моне. Выбор зафиксирован до запуска на test первого этапа. Пять образцов исключены из обучения. Объём доступных сведений о стиле у методов различается.",until=626)
    sub(636,"Что ограничивает выводы")
    para(662,"Взяты первые 25 фото COCO val2017 с license_id 4 [8]. В выборке много дорожных знаков и еды. Порядок строк, центральная обрезка квадрата и масштабирование Lanczos до 512 × 512 могут смещать результат. Среди 75 подготовленных файлов нет точных дублей.",until=728)
    note(735,"В карточке WikiArt лицензия не указана. Права на репродукции проверяются отдельно. У фото COCO лицензии Flickr Attribution, у аннотаций CC BY 4.0. Ссылки и SHA-256 приведены в data/manifest.json. Фотографии в отчёте ведут к источникам.")


def method_page():
    head(3,"Архитектура","Два способа передать стиль",
         "Во всех вариантах генерация начинается с одного и того же шума. Фотография задаёт контуры и подпись. Её цветовые значения напрямую в латент не переносятся.")
    i=303818
    strip(151,[photo(i),canny(i),picture(198),result(i,"ip_06")],
        ["COCO 303818","Canny 100 и 200","Моне, строка 198","IP-Adapter 0,6"],
        colors=[INK,INK,RUST,TEAL])
    sub(316,"Как сохраняется расположение объектов")
    para(342,"Canny на полутоновом фото даёт карту границ. ControlNet [3] обрабатывает её вместе с зашумлённым латентом, текстом и номером шага. Его остаточные признаки добавляются к признакам нисходящих блоков и центрального блока U-Net. Вес равен 1 на всех шагах. Так закрепляются контуры автобуса и дороги, но цвет и надписи могут измениться.",until=424)
    sub(429,"Где меняется U-Net")
    a=(U-21)/2
    for j,(title,t,formula) in enumerate([
        ("IP-Adapter [2]","OpenCLIP ViT-H/14 кодирует одну картину. Проектор превращает её глобальный вектор в токены. В U-Net у текста и картинки общие запросы, но отдельные ключи и значения. Вес умножает вклад внимания к картине. Через него могут перейти объекты и цвета образца.","A = A(text) + w(k) × A(image)"),
        ("LoRA [1]","К исходной матрице W добавляется произведение двух обученных матриц с внутренней размерностью r. Ранг задаёт ёмкость, а вес при генерации регулирует силу уже обученной поправки. При alpha = r коэффициент alpha/r равен 1. Картина при генерации не требуется.","W(k) = W + w(k) × (alpha/r) × BA")]):
        x=L+j*(a+21)
        rule(x,460,x+a,c=[RUST,TEAL][j],th=1.4)
        lab(x,471,title,12.2,"b",[RUST,TEAL][j])
        para(494,t,x=x,w=a,s=10.5,lead=14.4,until=615)
        lab(x,618,formula,10.7,"mono",INK2,limit=a)
    sub(656,"Что одинаково после подключения адаптера")
    para(681,"Текстовый CLIP даёт условие для U-Net. На каждом шаге модель предсказывает шум, а DDIM обновляет латент. CFG с коэффициентом 7,5 усиливает разность между условным предсказанием и ветвью с негативным запросом. После 30 шагов VAE декодирует латент 4 × 64 × 64 в RGB. Дальше работает штатный фильтр безопасности.",until=764)
    note(768,"IP-Adapter и LoRA включаются по отдельности. Третий вариант оставляет только текст и ControlNet.")

def train_page():
    head(4,"Обучение","Как обучены и проверены три LoRA",
         "У каждого ранга один и тот же бюджет из 240 обновлений. При batch size 1 без накопления это шесть проходов по 40 картинам. Всего выполнено 720 обновлений.")
    sub(151,"Одна итерация")
    para(177,"Заранее сохранены среднее и стандартное отклонение распределения VAE с масштабом SD 1.5 и признаки CLIP для подписи каждой картины. Каждый раз заново выбирается латент из этого распределения. На случайном шаге t от 0 до 999 к нему по расписанию DDPM добавляется гауссов шум. Функция потерь равна MSE между внесённым и предсказанным шумом.",until=251,s=10.65,lead=14.9)
    para(263,"К 128 линейным слоям внимания U-Net подключены LoRA для Q, K, V и выхода. Базовый U-Net работает в FP16. Матрицы LoRA, MSE и AdamW используют FP32. Gradient checkpointing экономит память за счёт повторного расчёта активаций. VAE, CLIP и исходные веса U-Net заморожены. IP-Adapter и ControlNet в обучении не участвуют.",until=340,s=10.65,lead=14.9)
    note(349,"AdamW, LR 0,0001 после 10 шагов разогрева, weight decay 0,01, ограничение нормы градиента 1, масштаб потерь 32. Seed 42 задаёт общий порядок картин, шаги t и шумы независимо от ранга.",until=393)
    sub(402,"Проверка на пяти картинах вне обучения")
    probe=read(F/"validation_probe.json")["results"]
    def errs(r):return [v["loss"] for v in probe if v["rank"]==r]
    b=errs(0)
    data=[["Без LoRA","0","-","-",fmt(mean(b),6),"-"]]
    for r in [4,8,16]:
        row=read(F/f"training/r{r}/summary.json")
        data.append([f"r = {r}",f"{row['trainable']:,}".replace(","," "),fmt(row["trainable"]/row["total"]*100,3)+" %",
                   fmt(row["seconds"],1),fmt(mean(errs(r)),6),str(sum(a<bb for a,bb in zip(errs(r),b)))+" / 20"])
    table(429,[82,111,84,69,84,81],["Вариант","Параметров","Доля U-Net","Цикл, с","MSE","Лучше базы"],data,h=23.8,special=(2,),bold=(4,))
    note(562,"Показаны число обучаемых параметров, их доля в U-Net с адаптером и время цикла без загрузки. На проверке взято среднее VAE, t равны 100, 400, 700 и 900. Для всех рангов вес равен 1, шумы совпадают (seed 31415). Последняя колонка считает пары с меньшей MSE из 20 комбинаций картины и шага.",until=618)
    sub(637,"Что именно подтверждают журналы")
    para(662,"У всех трёх LoRA изменились контрольные суммы параметров, у замороженных весов они совпали. Нормы градиента конечны и ненулевые. У r8 средняя ошибка за первые и последние 40 шагов равна 0,2062 и 0,2198. Эти отрезки содержат разные уровни шума. На одинаковых контрольных задачах MSE снизилась менее чем на 0,1 % у каждого ранга. Этого мало для вывода о выраженности стиля.",until=767,s=10.8,lead=15.2)
    note(770,"Файлы проверки доступны в final/training и final/validation_probe.json.")


def schedule_plot(y):
    x=L+64
    w=U-96
    h=110
    for v in (.5,1,1.5):
        yy=y+(1.5-v)*h
        rule(x,yy,x+w)
        lab(x-10,yy-4.55,fmt(v,1)+" m",9.25,"r",MUTE,"r")
    for j,t in enumerate(["ip_down","ip_06","ip_up"]):
        arm=ARMS[t]
        vals=[v/arm.mean for v in arm.scales()]
        c=[RUST,MUTE,TEAL][j]
        for k in range(29):
            rule(x+k/29*w,y+(1.5-vals[k])*h,x+(k+1)/29*w,y+(1.5-vals[k+1])*h,c,1.7)
        point(x,y+(1.5-vals[0])*h,2.55,c)
        point(x+w,y+(1.5-vals[-1])*h,2.55,c)
    for k in [0,5,10,15,20,25,29]:
        lab(x+w*k/29,y+h+9,str(k+1),9.2,"m",MUTE,"c")
    lab(L,y+h+9,"Шаг",9.2,"m",MUTE)
    for j,(dx,txt,c) in enumerate([(0,"Рост от 0,5m до 1,5m",TEAL),(188,"Постоянный m",MUTE),(346,"Спад от 1,5m до 0,5m",RUST)]):
        rule(L+dx,y-26,L+dx+15,c=c,th=2)
        lab(L+dx+21,y-31,txt,9.9,"m",c)


def protocol_page():
    head(5,"Эксперимент","Как проверялись параметры",
         "Проверены три гипотезы о роли ранга LoRA, потере деталей при усилении стиля и пользе позднего усиления адаптера. В каждой паре совпадают фото, текст, шум и карта Canny.")
    sub(151,"Из чего складываются 205 генераций")
    table(179,[87,214,151,59],["Блок","Конфигурации","Выборка","PNG"],[
        ["Разведка","9 LoRA, 3 IP, 4 расписания, 1 контроль","5 фото, seed 17","85"],
        ["Основной","IP и r8 с двумя режимами, контроль","20 фото, seed 17","100"],
        ["Повторы","IP 0,6 и LoRA r8 0,8","5 фото, seeds 29 и 43","20"]],left=(0,1,2),size=9.95,h=24,bold=(3,))
    para(292,"Полная сетка на dev пересекает ранги 4, 8 и 16 с весами 0,4, 0,8 и 1,2. Для IP-Adapter проверены веса 0,3, 0,6 и 0,9. Для test заранее выбраны средние точки сеток и режим роста. Так отдельная удачная сцена на dev не определяет выбор модели.",until=355)
    sub(371,"Как меняется вес за 30 шагов DDIM")
    schedule_plot(446)
    para(597,"При k от 0 до 29 прогресс равен k/29. Вес растёт как m × (0,5 + k/29) либо убывает как m × (1,5 - k/29). Средний вес m фиксирован. Для IP границы равны 0,3 и 0,9, для r8 они равны 0,4 и 1,2. По гипотезе слабое воздействие на ранних шагах позволит лучше сохранить композицию.",until=669,s=10.65,lead=14.65)
    para(679,"Вес первого шага задаётся до вызова модели. После шага k функция обратного вызова ставит вес для k + 1 [5, 6]. Перед каждым вызовом U-Net программа проверяет коэффициент во всех слоях адаптера. Значения записаны в JSON каждого изображения.",until=741,s=10.65,lead=14.65)
    note(751,"Равные средние веса позволяют менять форму расписания внутри метода. Численные значения IP и LoRA между собой не эквивалентны из-за разного механизма воздействия.",until=789)


def metrics_page():
    head(6,"Метрики","Как оценивался результат",
        "У каждого метода есть три отдельные оценки. Высокое совпадение границ может сочетаться с подменой объекта, а заметные мазки способны снизить численные метрики.")
    sub(150,"Композиция по Edge F1")
    para(176,"К обеим картинкам применяется Canny с порогами 100 и 200. Для каждой границы результата ищется исходная граница в окне 5 × 5 пикселей. Доля совпадений даёт точность P. Поиск в обратном направлении даёт полноту R. Итог равен 2PR / (P + R). Если обе карты пусты, F1 равен 1. Если пуста только одна карта или нет совпадений, F1 равен 0.",until=251,s=10.8,lead=14.9)
    sub(262,"Содержание по DINO")
    para(289,"DINO ViT-S/16 [4] обрабатывает фото и результат с одним и тем же преобразованием до 224 × 224. У каждого изображения берётся CLS последнего слоя без дополнительного пулера. Скалярное произведение векторов единичной длины даёт косинусную близость. Она реагирует и на смену внешнего вида, поэтому не гарантирует точность мелких деталей.",until=362,s=10.8,lead=14.9)
    sub(375,"Сходство с пятью картинами")
    para(401,"Один мультимодальный ИИ-ассистент, участвовавший в разработке, оценил 185 результатов с seed 17. На листах показаны фото и пять образцов. Методы, веса и метрики скрыты. Порядок перемешан для каждой сцены. Палитра образца могла выдать метод.",until=458,s=10.8,lead=14.9)
    table(463,[52,459],["Балл","Признаки для визуальной оценки"],[
        ["1","Чёрный кадр или нет заметных признаков живописи"],
        ["2","Преобладают тонировка и обводка, поверхность плоская или фотографическая"],
        ["3","Мазки видны на части кадра, крупные области остаются гладкими"],
        ["4","Цветовые пятна, свет и мазки согласованы на большей части изображения"],
        ["5","Цельная живописная фактура и цветные тени сопоставимы с образцами"]],left=(0,1),h=20.5,size=9.8)
    note(599,"Среднее по шкале 1-5 используется только для описания. Независимой оценки людьми нет. Для полного воспроизведения опубликованы рубрика, исходные оценки и сопоставление с PNG.",until=637)
    sub(645,"Парное сравнение и критерий успеха")
    para(671,"Чёрные кадры после штатного фильтра остаются в средних. Отдельно сравниваются пары, где есть оба изображения. Для 95 % интервала разности 2 000 раз выбираются с возвращением 20 фото (seed 42), затем берутся квантили 2,5 % и 97,5 %. Успех по плану требует роста стиля хотя бы на 0,5 балла при снижении каждой численной метрики не более чем на 0,03 относительно IP 0,6.",s=10.8,lead=15)


def references_page():
    head(15,"Приложение","Запуск, модели и источники",
         "Открытый репозиторий содержит три обученных адаптера, разбиение данных, журналы, исходные шумы, 205 PNG и их метрики. Для проверки архива GPU не требуется.")
    link(L,151,REPO,REPO,12.25)
    sub(188,"Как повторить одну пару")
    note(214,"После установки requirements.txt, подготовки данных и загрузки весов по инструкции в README выполните эту команду из корня проекта. Результаты сохраняются в tmp/live.",until=252)
    shade(L,254,U,29,PALE)
    lab(L+10,262,"python live_demo.py --photo 303818",11.2,"mono",TEAL,limit=U-20)
    para(301,"К первой подписи COCO дописано «, impressionist painting, visible brushstrokes». Отрицательный запрос одинаков для всех сцен и методов. Пунктуация взята из этапа 1. Шум сохранён в FP32 и передаётся в FP16. DDIM работает с eta = 0, шаги идут от 958 до 1 с интервалом 33. Код проверяет хеши исходных условий.",s=10.5,lead=14.45,until=362)
    lab(L,370,"Negative prompt     low quality, blurry, deformed, text, watermark",10.6,"mono",MUTE)
    sub(406,"Предобученные модели")
    cfg=read("config.json")
    rev=read("outputs/model_revisions.json")
    model_rows=[("SD 1.5","base","CreativeML OpenRAIL-M"),("ControlNet Canny v1.1","controlnet","CreativeML OpenRAIL-M"),("IP-Adapter SD 1.5","ip_adapter","Apache-2.0 по карточке"),("DINO ViT-S/16","dino","Apache-2.0")]
    table(433,[190,122,199],["Модель","Ревизия","Условия"],[(name,rev[cfg[key]][:10],license) for name,key,license in model_rows],h=22,left=(0,1,2))
    for j,(_,key,_) in enumerate(model_rows):
        url="https://huggingface.co/"+cfg[key]+"/tree/"+rev[cfg[key]]
        pdf.linkURL(url,(L,H-477-22*j,R,H-455-22*j),relative=0,thickness=0)
    note(555,"Строки таблицы открывают закреплённые версии. Выбран стандартный ip-adapter_sd15.safetensors с энкодером из h94/IP-Adapter. Ограничения моделей и данных приведены в SOURCES.md.",until=600)
    sub(610,"Статьи, реализация и данные")
    refs=[("1   Hu et al. · LoRA","https://arxiv.org/abs/2106.09685"),
          ("2   Ye et al. · IP-Adapter","https://arxiv.org/abs/2308.06721"),
          ("3   Zhang et al. · ControlNet","https://arxiv.org/abs/2302.05543"),
          ("4   Caron et al. · DINO","https://arxiv.org/abs/2104.14294"),
          ("5   Diffusers 0.35.1 · IP-Adapter","https://huggingface.co/docs/diffusers/v0.35.1/using-diffusers/ip_adapter"),
          ("6   Diffusers · ControlNet и callback","https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/controlnet/pipeline_controlnet.py"),
          ("7   WikiArt · huggan/wikiart","https://huggingface.co/datasets/huggan/wikiart"),
          ("8   COCO · phiyodr/coco2017","https://huggingface.co/datasets/phiyodr/coco2017")]
    for j,(title,url) in enumerate(refs):
        link(L+(j//4)*257,641+(j%4)*24,title,url,10.25,246)
    note(749,"Код и текст подготовлены с помощью ИИ. Экспериментальные значения получены локальным запуском. Визуальную разметку выполнил ИИ-ассистент. Числа в таблицах округлены после расчёта.")


def read_results():
    global score,summary,visual
    score={(r["tag"],r["image_id"],r["seed"]):r for r in read(F/"metrics.json")}
    summary=read(F/"summary.json")
    visual={(r["tag"],int(r["image_id"])):int(r["score"]) for r in csv.DictReader((F/"visual.csv").open())}
    assert len(score)==summary["total"]==205 and len(visual)==185
    assert summary["stage1_exact_png_matches"]==25


def style(tag,ids=TEST):
    return mean(visual[tag,i] for i in ids)


def diff(a="r8_08",b="ip_06",field="dino_cosine",valid=False):
    return summary["differences"][a+"-minus-"+b][field]["joint_valid" if valid else "all"]


def eligible(a,b,ids=TEST):
    return [i for i in ids if not any(score[t,i,17]["filtered"] for t in [a,b])]


def signed(v,n=3):
    return fmt(v,n,True)


def metrics_row(t,dev=False):
    ids=DEV if dev else TEST
    g=summary["dev" if dev else "test"][t]
    return [fmt(g["edge_f1"]),fmt(g["dino_cosine"]),fmt(style(t,ids),1 if dev else 2),str(g["filtered"])]


def triple(y,i,order=("ip_06","r8_08"),seed=17,labels=None):
    paths=[photo(i)]+[result(i,t,seed) for t in order]
    if labels is None:
        labels=[f"COCO {i}"]+[NAMES[t] for t in order]
    meta=["Edge F1  /  DINO  /  стиль" if seed==17 else "Edge F1  /  DINO"]
    for t in order:
        row=score[t,i,seed]
        meta.append("  /  ".join([fmt(row["edge_f1"]),fmt(row["dino_cosine"])]+([str(visual[t,i])+" из 5"] if seed==17 else [])))
    return strip(y,paths,labels,metas=meta,colors=[MUTE]+[RUST if t.startswith("ip") else TEAL for t in order])


def ci_text(g,n=3):
    return "["+fmt(g["ci95"][0],n)+" … "+fmt(g["ci95"][1],n)+"]"


def diff_line(y,rows,scale=.10):
    # Paired bootstrap intervals on the same signed, centred scale.
    x0=L+214
    half=91
    y0=y+23
    lab(L,y,"Разность средних",9.5,"b",INK2)
    lab(L+326,y,"Оценка",9.5,"b",INK2)
    lab(R,y,"95 % интервал",9.5,"b",INK2,"r")
    for k in [-1,0,1]:
        x=x0+k*half
        lab(x,y,"0" if k==0 else signed(k*scale,2),9,"m",MUTE,"c")
        rule(x,y+16,x,y0+len(rows)*25-2,c=MUTE if k==0 else LINE,th=.65)
    for j,(label_txt,g,col) in enumerate(rows):
        yy=y0+25*j+6
        lo,hi=g["ci95"]
        assert max(abs(lo),abs(hi))<scale
        a=x0+lo/scale*half
        b=x0+hi/scale*half
        x=x0+g["mean"]/scale*half
        lab(L,yy-5,label_txt,10.1,"m",INK,limit=107)
        rule(a,yy,b,yy,col,1.65)
        rule(a,yy-3,a,yy+3,col,1.2)
        rule(b,yy-3,b,yy+3,col,1.2)
        point(x,yy,3.3,col)
        lab(L+365,yy-5,signed(g["mean"]),10,"m",col,"r")
        lab(R,yy-5,ci_text(g),10,"r",INK,"r")
    return y0+len(rows)*25


def test_page():
    head(7,"Результаты","Сравнение на 20 тестовых фотографиях",
        "На всех 20 сценах seed равен 17. Время указано по медиане после прогрева. Все 25 PNG для IP-Adapter 0,6 побайтно совпали с результатами первого этапа.")
    table(154,[135,78,69,74,84,71],["Метод","Edge F1","DINO","Стиль / 5","Фильтр","Секунд"],
          [[NAMES[t],*metrics_row(t),fmt(summary["test"][t]["median_seconds"],1)] for t in MAIN],
          h=24.5,special=(1,),bold=(1,2),size=10.25)
    note(315,"В столбце «Фильтр» указано количество чёрных кадров из 20. Контроль без адаптера сохраняет тот же стилевой запрос. Значения для растущего веса усреднены по фото, как и для постоянного.",until=353)
    sub(365,"Парные разности для LoRA r8 0,8 и IP-Adapter 0,6")
    valid=eligible("r8_08","ip_06")
    rows=[(name+suffix,diff(field=f,valid=v),TEAL if not v else RUST)
          for v,suffix in [(False,", все"),(True,", оба видны")] for name,f in [("F1","edge_f1"),("DINO","dino_cosine")]]
    bound=max(abs(x) for _,g,_ in rows for x in g["ci95"])
    scale=max(.05,(math.floor(bound/.05)+1)*.05)
    diff_line(400,rows,scale)
    note(534,f"Из значения LoRA вычтено значение IP. Справа от нуля значение у LoRA выше. Верхние две строки охватывают все 20 пар, нижние только {len(valid)} пар без срабатывания фильтра в обоих вариантах.",until=582)
    sub(591,"Что меняет сам адаптер")
    para(618,TEST_DETAIL,until=706)
    para(709,TEST_VERDICT,until=786,s=10.8,lead=14.9)


def dev_page():
    head(8,"Параметры","Влияние ранга и силы адаптера",
         "На пяти отдельных фото dev каждый вариант использует шум 17. Сравнение внутри строк с одним рангом изолирует коэффициент применения. Между рангами совпадают и условия обучения.")
    grid=[]
    for rank in [4,8,16]:
        for code in ["04","08","12"]:
            t=f"r{rank}_{code}"
            grid.append(["LoRA",str(rank),fmt(ARMS[t].mean,1),*metrics_row(t,True)])
    for code in ["03","06","09"]:
        t=f"ip_{code}"
        grid.append(["IP-Adapter","-",fmt(ARMS[t].mean,1),*metrics_row(t,True)])
    grid.append(["Без адаптера","-","-",*metrics_row("control",True)])
    table(152,[112,50,60,84,68,74,63],["Метод","Ранг","Вес","Edge F1","DINO","Стиль / 5","Фильтр"],grid,h=20.3,special=(4,10),size=10.1)
    note(450,"Выделены постоянные конфигурации основного теста. Срабатывание фильтра на одном фото меняет долю доступных результатов на 20 процентных пунктов. Выводы по dev предварительные.",until=492)
    sub(501,"H1. Помогает ли больший ранг")
    para(527,DEV_RANK,until=618)
    sub(635,"H2. Чем приходится платить за силу стиля")
    para(660,DEV_WEIGHT,until=783)


def dynamic_page():
    head(9,"Расписания","Что меняет момент усиления стиля",
        "Внутри каждого метода средний коэффициент остаётся прежним. На dev проверены оба направления изменения, на test проверен рост относительно постоянного веса.")
    top=[("IP-Adapter","ip_06","ip_up","ip_down"),("LoRA r8","r8_08","r8_up","r8_down")]
    rows=[]
    for name,flat,up,down in top:
        for t,v in zip([flat,up,down],["Постоянный","Рост","Спад"]):
            rows.append([name,v,*metrics_row(t,True)])
    tag(150,"DEV   /   5 ФОТО")
    table(171,[98,109,78,67,87,72],["Метод","Вес","Edge F1","DINO","Стиль / 5","Фильтр"],rows,left=(0,1),h=21.5,special=(1,4))
    tag(342,"TEST   /   РОСТ МИНУС ПОСТОЯННЫЙ ВЕС, 20 ФОТО")
    pairs=[]
    for name,flat,up,_ in top:
        for k,mt in [("edge_f1","F1"),("dino_cosine","DINO")]:
            pairs.append([name,mt,diff(up,flat,k)])
    data=[[a,mt,signed(g["mean"]),ci_text(g),f'{g["wins"]} / 20'] for a,mt,g in pairs]
    table(363,[124,80,92,131,84],["Метод","Метрика","Разность","95 % интервал","Выше"],data,h=22.5,left=(0,1),bold=(2,))
    note(493,"В последнем столбце указано, на скольких фото метрика строго выросла. Совпадения в это число не входят. Для постоянного и растущего веса использован один и тот же обученный адаптер.",until=534)
    sub(547,"H3. Помогает ли позднее усиление")
    para(574,DYNAMIC_TEXT,until=680)
    para(686,DYNAMIC_VALID,s=10.8,lead=15,until=784)


def case_page(n,title,intro,examples):
    head(n,"Визуальный анализ",title,intro)
    for y,(i,order,txt) in zip([148,469],examples):
        end=triple(y,i,order)
        para(end+6,txt,s=10.6,lead=14.55,until=y+294)
        if y==148:rule(L,450)
    note(770,"Каждая тройка использует одну фотографию и seed 17. Балл стиля выставлен до раскрытия названий.")


def qualitative_a():
    case_page(10,*GOOD)


def qualitative_b():
    case_page(11,*BAD)


def sensitivity_page():
    head(12,"Устойчивость","Что зависит от начального шума",
         "Для двух постоянных конфигураций взята каждая четвёртая тестовая фотография, начиная со второй. Все три шума проверены на одних и тех же пяти сценах.")
    data=[]
    for seed in [17,29,43]:
        group=summary["seed_groups"][str(seed)]
        a,b=group["r8_08"],group["ip_06"]
        data.append([str(seed)]+[fmt(d[k]) for k in ["edge_f1","dino_cosine"] for d in (b,a)]
                    +[signed(a["dino_cosine"]-b["dino_cosine"])])
    table(150,[65,75,82,82,92,115],["Seed","F1 IP","F1 LoRA","DINO IP","DINO LoRA","Разница DINO"],data,
          size=10.35,h=23.5,bold=(5,))
    note(259,"COCO 303818, 565778, 418281, 486438 и 39956. Разница вычислена как LoRA минус IP. Строка seed 17 относится к этим пяти фото, поэтому отличается от основной таблицы на странице 7.",until=300)
    sub(311,"Одна сцена, три начальных шума")
    i=SEED_EXAMPLE
    strip(342,[result(i,"ip_06",s) for s in [17,29,43]],
          [f"IP 0,6    /    seed {s}" for s in [17,29,43]],
          metas=[f'DINO   {fmt(score["ip_06",i,s]["dino_cosine"])}' for s in [17,29,43]])
    para(557,SEED_TEXT,until=628,s=10.65,lead=14.75)
    sub(643,"Пять фотографий остаются пятью наблюдениями")
    g=summary["seed_paired"]
    e,d=g["edge_f1"],g["dino_cosine"]
    para(671,f'Для каждого фото усреднены три парные разности, затем выполнен bootstrap по фото. Средняя разность F1 равна {signed(e["mean"])} с интервалом {ci_text(e)}, а DINO равна {signed(d["mean"])} с интервалом {ci_text(d)}. Это проверка чувствительности на малой части выборки. Отдельных повторов обучения с другими инициализациями не было.',s=10.8,lead=15,until=785)


def conclusion_page():
    head(14,"Выводы","Где пригодится каждый метод",BOTTOM_LINE)
    sub(151,"Когда есть один образец")
    para(177,WHY_IP,until=253)
    sub(263,"Когда есть коллекция работ")
    para(289,WHY_LORA,until=376)
    sub(387,"Как фактический эксперимент отличается от плана")
    table(416,[116,186,209],["Условие","Рубежный план","Фактически"],[
        ["На один ранг","750 обновлений, накопление 4","240 обновлений, без накопления"],
        ["Все конфигурации","555 генераций, три шума","205 генераций, повторы на 5 фото"],
        ["Выбор для test","По оценкам на dev","Центр сеток и рост веса"],
        ["Оценка стиля","Два человека","Один ИИ-ассистент"]],h=22.5,left=(0,1,2),size=9.7)
    secs=summary["total_seconds"]
    train_secs=sum(read(F/f"training/r{r}/summary.json")["seconds"] for r in (4,8,16))
    note(543,f'Apple M4 Pro, 24 ГБ общей памяти, MPS, Python 3.12, PyTorch 2.6, Diffusers 0.35.1, PEFT 0.17.1. Обучение заняло {fmt(train_secs/60,1)} мин, сумма времён генерации {fmt(secs/60,1)} мин. С частью вызовов IP совпала проверка MSE. Медиана памяти драйвера MPS в конце вызова на test равна 8,76 ГиБ у IP 0,6 и 7,60 ГиБ у r8 0,8. Пиковая память не измерялась.',until=608)
    sub(628,"Ограничения и следующая проверка")
    para(655,NEXT_STEPS,s=10.8,lead=15,until=784)


def cover_page():
    head(1,"Рахим Гулямов","Диффузионные методы переноса стиля")
    lab(L,69,"Диффузионные методы",30.5,"b",INK)
    lab(L,103,"переноса стиля",30.5,"b",INK)
    para(154,"LoRA и IP-Adapter с общим ControlNet Canny на Stable Diffusion 1.5",s=14.8,lead=19,f="m",color=TEAL,until=201)
    i=COVER_ID
    strip(207,[photo(i),result(i,"ip_06"),result(i,"r8_08")],
          [f"COCO {i}","IP-Adapter, вес 0,6","LoRA, ранг 8, вес 0,8"],colors=[MUTE,RUST,TEAL],font=10.5)
    para(418,ABSTRACT,s=12.7,lead=17.6,f="m",until=525)
    table(537,[138,91,94,97,91],["На 20 фото","Edge F1","DINO","Стиль / 5","Фильтр"],
          [[NAMES[t],*metrics_row(t)] for t in ("ip_06","r8_08","control")],
          size=10.7,h=24.5,special=(1,))
    note(650,"Средние для seed 17 с учётом чёрных кадров. Визуальную оценку по шкале 1-5 выполнил один ИИ-ассистент. Подробное парное сравнение и интервалы приведены на странице 7.",until=696)
    rule(L,712,c=TEAL)
    tag(728,"КОД, ОБУЧЕННЫЕ АДАПТЕРЫ И РЕЗУЛЬТАТЫ")
    link(L,750,REPO,REPO,11.6)


def build():
    import subprocess
    global pdf
    read_results()
    subprocess.run([sys.executable,"audit_style.py"],check=True)
    dest=ROOT/"output/pdf/FINAL_REPORT.pdf"
    dest.parent.mkdir(exist_ok=True,parents=True)
    temp=ROOT/"tmp/pdfs/checked.pdf"
    temp.parent.mkdir(exist_ok=True,parents=True)
    pdf=Canvas(str(temp),pagesize=A4,pageCompression=1,invariant=1)
    pdf.setTitle("Диффузионные методы переноса стиля. Итоговый проект")
    pdf.setAuthor("Рахим Гулямов")
    pdf.setSubject("LoRA и IP-Adapter с ControlNet Canny на SD 1.5")
    fns=[cover_page,source_page,method_page,train_page,protocol_page,metrics_page,
         test_page,dev_page,dynamic_page,qualitative_a,qualitative_b,sensitivity_page,
         palette_page,conclusion_page,references_page]
    assert len(fns)==PAGES
    for i,fn in enumerate(fns,1):
        fn()
        assert page==i
        pdf.showPage()
    pdf.save()
    os.replace(temp,dest)
    print(dest,dest.stat().st_size,sha(dest))


# Interpretation of the preserved experiment. Revisit these passages after retraining.


SEED_EXAMPLE=486438
SEED_TEXT=("На фото 486438 за пончиками видны рука и одежда человека. С seed 29 возникает арка, которую легко принять за часть города. В верхней части карты Canny почти нет линий. F1 меняется лишь от 0,612 до 0,630, хотя DINO при появлении арки падает до 0,378. Сходство с архитектурой образца не доказывает прямое копирование.")

TEST_DETAIL=("LoRA превосходит IP по F1 на 15 из 20 фото. Оба интервала F1 лежат выше нуля, а по DINO включают ноль. Относительно контроля без адаптера у r8 разности составляют -0,004 по F1 и +0,002 по DINO. Оба интервала включают ноль. Это ограничивает вывод о вкладе обучения в сохранение сцены.")
TEST_VERDICT=("Для 19 общих кадров дополнительно измерено среднее абсолютное изменение RGB относительно контроля на шкале 0-255. По всем пикселям и каналам у r8 оно равно 7,05, у IP 39,22. LoRA слабее меняет картинку. Сама величина изменения не измеряет художественное качество.")


def palette_page():
    head(13,"Дополнительный анализ","Палитра одной картины и стиль в целом",
        "После просмотра первых результатов возник дополнительный вопрос. Становится ли цветовая гамма ближе именно к выбранной картине Моне или ко всему набору образцов?")
    i=565778
    strip(155,[picture(198),result(i,"ip_06"),result(i,"r8_08"),result(i,"control")],
          ["Моне, строка 198","IP-Adapter 0,6","LoRA r8 0,8","Без адаптера"],
          colors=[RUST,RUST,TEAL,MUTE])
    note(309,"COCO 565778, seed 17. В варианте IP-Adapter у вагона и облаков появляется характерный сиреневый оттенок. Направление рельсов сохраняется при всех трёх условиях.",until=349)
    sub(359,"Расстояние между распределениями цвета")
    para(385,"Для каждого кадра рассчитана гистограмма 16 × 16 по цветовым каналам a и b пространства Lab в OpenCV. Гистограммы нормированы на число пикселей. Расстояние Хеллингера равно длине разности покомпонентных квадратных корней двух распределений, делённой на корень из двух. Ноль соответствует полному совпадению гистограмм.",until=461,s=10.65,lead=14.7)
    stats=read(F/"palette.json")["stats"]
    tab=[]
    for t in ("ip_06","r8_08","control"):
        v=stats[t]
        tab.append([NAMES[t],fmt(v["reference"]),fmt(v["other_four"]),f'{v["closest_is_198"]} из {v["n"]}'])
    table(472,[140,118,134,119],["Вариант","До Моне 198","До остальных 4","Ближе всего 198"],tab,h=23.7,special=(0,))
    note(581,"Учтены 19 тестовых сцен без закрытых кадров во всех трёх вариантах. В третьем столбце сначала усреднены расстояния до четырёх отдельных работ. В последнем подсчитаны случаи, когда работа 198 оказалась ближайшей из пяти.",until=634)
    sub(649,"Что можно сказать по цвету")
    para(676,"Относительно картины 198 IP-Adapter оказался ближе к её палитре, чем LoRA, на всех 19 сценах. Для остальных четырёх средние расстояния у двух методов различаются всего на 0,006. Гистограмма не видит расположения мазков и освещения. По ней нельзя приравнять попадание в палитру образца к освоению всего направления.",until=780)


GOOD=("Где стиль и сюжет совместимы",
      "На двух сценах с чёткими силуэтами видно, как меняются цвет и мелкие детали. Слева показано фото, далее два варианта с постоянными весами.",
      [(456496,("ip_06","r8_08"),"У Эйфелевой башни сохраняются сидящая фигура, линия скамьи и две птицы. Обе ветви окрашивают чёрно-белое фото. В IP-Adapter холодные пятна связывают фон и передний план. В LoRA птица справа становится светлой, а лицо остаётся без деталей."),
       (418281,("ip_06","r8_08"),"У обеих версий сохраняются силуэт коровы и шпили на заднем плане. На картине IP-Adapter корова ближе по цвету к оригиналу. У LoRA она стала ярко-рыжей на фоне охристой стены. Даже очень точные границы не фиксируют цвет животного.")])
BAD=("Когда границы вводят в заблуждение",
     "На обеих фотографиях крупные контуры сохранены. Сравнение мелких объектов и фона выявляет изменения, которые легко пропустить при оценке по F1.",
     [(572517,("ip_06","r8_08"),"У белого медведя на исходном снимке видна птица с расправленными крыльями. В обеих генерациях крылья сливаются со светлым фоном, а вода становится похожа на снег. По крупному силуэту медведя сцену ещё можно узнать, но связь между объектами почти потеряна."),
      (122745,("ip_06","r8_08"),"У знака STOP сохранились буквы и восьмиугольная форма. В версии IP-Adapter тёмная ночная сцена превратилась в городской пейзаж с бликами, похожими на отражения в воде. LoRA удержала темноту, но поменяла цвет знака. Ни одна из версий не воспроизвела мелкую надпись.")])


COVER_ID=474028
ABSTRACT=("На 20 фото LoRA точнее сохранила границы, но по этому показателю почти совпала с генерацией без адаптера. IP-Adapter лучше передал палитру образца и получил более высокую оценку стиля. При постепенном росте веса заметного выигрыша у обоих методов нет.")
DYNAMIC_TEXT=("В обеих ветвях интервалы парных разностей включают ноль. У LoRA средние сдвинулись меньше чем на 0,002, и по одному изображению разницу между режимами трудно увидеть. У IP-Adapter обе средние метрики снизились. Нарастающий вес не дал ожидаемого преимущества в сохранении композиции.")
DYNAMIC_VALID=("Для каждого из 20 фото баллы стиля при переходе от постоянного к растущему весу совпали внутри каждого метода. Шкала грубая, поэтому небольшие зрительные различия могли остаться незамеченными. В обоих режимах IP-Adapter фильтр скрыл кадр COCO 502737. На 19 видимых парах разница у IP составила -0,019 по F1 и -0,012 по DINO.")
BOTTOM_LINE=("Критерий успеха LoRA не достигнут. При сохранении сцены в пределах заданных порогов оценка стиля снизилась на 0,75 балла вместо ожидаемого роста хотя бы на 0,5.")
WHY_IP=("Для передачи палитры одной картины подходит IP-Adapter с весом 0,6. Он опередил LoRA по стилю на 15 из 20 снимков. На четырёх оценки равны, один кадр скрыл фильтр. В 19 видимых парах средние баллы равны 3,47 у IP и 2,63 у LoRA. На фоне могут появиться детали образца.")
WHY_LORA=("Для серии изображений без образца на входе удобна LoRA. Здесь у r8 значение F1 выше, чем у IP. При этом баллы стиля совпали с контролем на всех 20 сценах. Для этих данных стоит сначала проверить один текст и ControlNet. Если результат уже подходит, дополнительное обучение может не окупиться.")
NEXT_STEPS=("Бюджет сокращён, чтобы на одном GPU сохранить всю сетку параметров и 20 тестовых сцен. Шесть проходов могли оказаться недостаточными для разнородного корпуса. Эффект одного образца нельзя переносить на весь импрессионизм. Следующий эксперимент должен сравнить более длительное обучение и несколько образцов IP, фиксируя бюджет и три шума для всех фото. Отдельно нужны независимые оценки людей и проверка их согласия. SDXL и другие стили в исследование не входили.")

DEV_RANK=("При весе 0,8 рост ранга с 4 до 16 увеличил число параметров вчетверо. F1 вырос с 0,876 до 0,881. Средний балл стиля равен 2,4 у всех девяти LoRA и у контроля. Больший ранг не дал видимого преимущества на этой шкале. Пяти сцен и одного обучения на ранг мало для выбора лучшего варианта.")
DEV_WEIGHT=("При росте веса r8 с 0,4 до 1,2 среднее изменение RGB относительно контроля выросло с 3,15 до 8,58 на шкале 0-255. Ухудшения F1 и DINO не видно. У IP при весах 0,6 и 0,9 фильтр скрыл фото 403385. На четырёх общих сценах при весах 0,3, 0,6 и 0,9 средний F1 равен 0,903, 0,896 и 0,886. DINO снизился с 0,591 до 0,550. Оценка стиля выросла с 3,00 до 3,25 уже при весе 0,6 и дальше не изменилась.")


if __name__=="__main__":
    build()
