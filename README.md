# Cat/Dog Breed Classifier

Веб-приложение для определения, кошка или собака на фото, и предсказания породы.

## Структура датасета

Положи фото так:

```text
data/
  train/
    cat/
      bengal/
        img001.jpg
      siamese/
        img002.jpg
    dog/
      beagle/
        img003.jpg
      husky/
        img004.jpg
```

Если есть отдельная валидация, добавь:

```text
data/
  val/
    cat/
      bengal/
    dog/
      beagle/
```

Если папки `val` нет, `train.py` сам сделает разбиение.

## Установка

```powershell
cd outputs\catdog_breed_app
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Обучение

Для твоего датасета `Cats-and-Dogs-Breed-Dataset-main` команда такая:

```powershell
python train.py --data-dir Cats-and-Dogs-Breed-Dataset-main --epochs 8 --batch-size 16
```

Скрипт понимает оба формата:

```text
Cats-and-Dogs-Breed-Dataset-main/
  TRAIN/
    abyssinian/
    american_bulldog/
    ...
```

и:

```text
data/
  train/
    cat/
      bengal/
    dog/
      beagle/
```

```powershell
python train.py --data-dir data --epochs 8 --batch-size 16
```

Если при первом запуске PyTorch не сможет скачать предобученные веса, можно обучить с нуля:

```powershell
python train.py --data-dir data --epochs 20 --batch-size 16 --no-pretrained
```

После обучения появятся:

```text
artifacts/model.pt
artifacts/labels.json
```

## Запуск веб-приложения

```powershell
uvicorn app:app --reload
```

Открой:

```text
http://127.0.0.1:8000
```

## Публикация на GitHub Pages

GitHub Pages не запускает Python/FastAPI, поэтому для GitHub нужна статическая версия.
Она лежит в папке `docs` и использует ONNX Runtime Web.

Сначала экспортируй обученную модель:

```powershell
pip install onnx
python export_to_docs.py
```

После этого в `docs` появятся:

```text
model.onnx
labels.json
```

Дальше загрузи проект в GitHub и в настройках репозитория выбери:

```text
Settings -> Pages -> Build and deployment -> Deploy from a branch -> main / docs
```

## Советы по качеству

- Для каждой породы желательно хотя бы 100-200 фото.
- Не смешивай породы в одной папке.
- Названия пород лучше писать латиницей без пробелов: `german_shepherd`, `maine_coon`.
- Для хорошего результата используй фото с разными фонами, углами, освещением и возрастом животного.
