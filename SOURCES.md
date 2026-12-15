# Источники и ограничения использования

Проверено 05.11.2026. Точные commit SHA моделей сохранены в `outputs/model_revisions.json`.

1. Hu et al. LoRA. https://arxiv.org/abs/2106.09685
2. Ye et al. IP-Adapter. https://arxiv.org/abs/2308.06721
3. Zhang et al. ControlNet. https://arxiv.org/abs/2302.05543
4. Caron et al. DINO. https://arxiv.org/abs/2104.14294
5. Diffusers v0.35.1: IP-Adapter. https://huggingface.co/docs/diffusers/v0.35.1/using-diffusers/ip_adapter
6. Diffusers v0.35.1: pipeline / callback. https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/controlnet/pipeline_controlnet.py
7. SD 1.5 mirror: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
   CreativeML OpenRAIL-M. Это зеркало исходного SD 1.5, не официальный репозиторий Runway.
8. IP-Adapter SD 1.5: https://huggingface.co/h94/IP-Adapter
   Карточка: Apache-2.0. Выбран `models/ip-adapter_sd15.safetensors`, глобальный OpenCLIP ViT-H/14 embedding;
   image encoder из того же репозитория. Права на исходный encoder и его данные не заменяются лицензией нашего кода.
9. ControlNet Canny: https://huggingface.co/lllyasviel/control_v11p_sd15_canny
   Карточка указывает CreativeML OpenRAIL-M (метка openrail).
10. DINO ViT-S/16: https://huggingface.co/facebook/dino-vits16
    Apache-2.0, ImageNet-1k, вход 224 px по штатному processor.
11. WikiArt: https://huggingface.co/datasets/huggan/wikiart
    Лицензия карточки **unknown**. Исторический автор не означает автоматически свободную лицензию цифровой репродукции.
    Поднабор используется локально для учебного исследования; нет утверждения, что все изображения CC0.
    Публикуются идентификаторы/авторы/хеши, а не весь набор картин.
12. COCO metadata mirror: https://huggingface.co/datasets/phiyodr/coco2017
    Оригинал и условия: https://cocodataset.org/#termsofuse
    Изображения хранятся в официальном S3 bucket `images.cocodataset.org`.
    У каждого фото собственная Flickr-лицензия; выбраны только license_id=4 (Attribution).
    Аннотации COCO - CC BY 4.0; это не общая лицензия всех фото.

Полные предобученные модели скачиваются напрямую из указанных публичных репозиториев с фиксацией SHA.
На этапе 2 в final/training добавлены только три набора обученных параметров LoRA. Они предназначены
для работы с указанной SD 1.5. При использовании моделей действуют их собственные лицензии.
Объём скачивания примерно 6 ГБ; для окружения, весов и результатов стоит иметь 12 ГБ свободного диска.
Код - авторская реализация для учебного проекта, подготовленная с помощью ИИ.
