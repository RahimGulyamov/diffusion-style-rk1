import base64
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
files=['requirements.txt','config.json','common.py','prepare_data.py','download_models.py','baseline.py','evaluate.py',
       'validate_artifacts.py','build_report.py','EXPERIMENT_PLAN.md','DEFENSE.md','SOURCES.md',
       'data/manifest.json','outputs/model_revisions.json']
payload={p:base64.b64encode((ROOT/p).read_bytes()).decode() for p in files}
cells=[]
def md(text): cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(True)))
def code(text): cells.append(dict(cell_type='code',metadata={},source=text.splitlines(True),execution_count=None,outputs=[]))
md('# РК1: диффузионный перенос стиля\n\nSD 1.5 + ControlNet Canny + IP-Adapter. Автор: Гулямов Рахим.\n\n'
   'Выберите **Runtime → Change runtime type → T4 GPU**, затем **Run all**. '
   'Это повтор baseline, обучение LoRA на этапе 1 не запускается. '
   'Скачивается около 6 ГБ весов; запуск может занять десятки минут. '
   'Публичные веса не требуют API-токена. Данные/параметры/ревизии зафиксированы. '
   'Результаты CUDA могут отличаться от исходных MPS; сравнивать методы следует на одном backend.')
code('from pathlib import Path\nimport base64, json, os\nroot = Path("/content/diffusion_style_rk1")\nroot.mkdir(exist_ok=True)\npayload = '+repr(payload)+'\nfor name, encoded in payload.items():\n    path = root / name\n    path.parent.mkdir(parents=True, exist_ok=True)\n    path.write_bytes(base64.b64decode(encoded))\nos.chdir(root)\nprint("Project ready:", root)\n')
code('import subprocess, sys\nsubprocess.run([sys.executable,"-m","pip","install","-q","-r","requirements.txt","reportlab==4.4.3","pypdf==6.1.1"],check=True)\n# GPU work is always in new processes, avoiding stale imports after pip.\nsubprocess.run(["nvidia-smi"],check=True)\n')
md('## Подготовка и проверка\n\nФиксированный manifest не позволяет незаметно поменять выборку. Если источник обновился, скрипт остановится с сообщением о drift.')
code('subprocess.run([sys.executable,"prepare_data.py"],check=True)\nsubprocess.run([sys.executable,"validate_artifacts.py","--data-only"],check=True)\nsubprocess.run([sys.executable,"download_models.py"],check=True)\n')
md('## Baseline\n\n25 фотографий, один seed 17, DDIM 30 шагов. PNG и протокол сохраняются после каждого изображения; повтор ячейки продолжит прерванный запуск.')
code('subprocess.run([sys.executable,"baseline.py"],check=True)\nsubprocess.run([sys.executable,"evaluate.py"],check=True)\nsubprocess.run([sys.executable,"validate_artifacts.py"],check=True)\nprint(Path("outputs/summary.json").read_text())\n')
code('from IPython.display import display, Image\nrecords = json.loads(Path("outputs/records.json").read_text())\nfor r in [r for r in records if r["split"] == "test"][:3]:\n    print(r["image_id"], r["prompt"])\n    display(Image(filename=r["output"], width=384))\n')
md('## Отчёт и скачивание\n\nPDF собирается из результатов текущего запуска. Архив содержит данные и outputs, но не многогигабайтные базовые веса.')
code('subprocess.run([sys.executable,"build_report.py"],check=True)\nimport zipfile\narchive = Path("/content/diffusion_style_results.zip")\nwith zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:\n    for p in root.rglob("*"):\n        rel = p.relative_to(root)\n        if p.is_file() and rel.parts[0] not in {"models","__pycache__",".git"} and p.suffix != ".pyc":\n            z.write(p, "diffusion_style_rk1/"+str(rel))\nfrom google.colab import files\nfiles.download(str(archive))\n')
notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'colab':{'name':'diffusion_style_colab.ipynb','provenance':[]},
          'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'accelerator':'GPU'},'cells':cells}
for i,c in enumerate(cells): c['id']=f'cell-{i:02d}'
(ROOT/'diffusion_style_colab.ipynb').write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
print('Notebook generated:',len(cells),'cells')
