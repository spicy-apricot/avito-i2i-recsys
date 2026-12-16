# avito-i2i-recsys

Тестовое задание Авито по рекомендациям объявлений. Для работы с таблицами проект использует Python и DuckDB.

## Подготовка данных и окружения

Из корня клона на macOS или Linux выполните:

```bash
make setup
```

Понадобятся Make и Python 3.11 или новее. По умолчанию используется команда `python3.11`. Если подходящая версия установлена как `python3`, выполните `make setup PYTHON=python3`.

Команда создаёт окружение `.venv/`, устанавливает зависимости из `requirements.txt` и готовит таблицы в `data/`. Она сначала проверяет уже распакованные файлы, затем ищет `~/Downloads/public_dataset.zip`. Если ZIP отсутствует, скачивает его из [приватного релиза dataset-v1](https://github.com/spicy-apricot/avito-i2i-recsys/releases/tag/dataset-v1). Для скачивания нужен GitHub CLI (`gh`) со входом в аккаунт, которому доступен репозиторий. Для работы с локальным ZIP достаточно Python и Make.

Если архив лежит в другом месте:

```bash
make setup ARCHIVE="/путь к данным/public_dataset.zip"
```

SHA-256 архива — `2cce2d3672be5735bd575e517706a41bd1c4a0e5db941bdfbc18a5268765289c`. При распаковке создаются `catalog.parquet`, `history.parquet`, `requests.parquet`, `requests_extra.parquet` и `README.md` с описанием полей от Авито. При скачивании из релиза временно потребуется около 3,6 ГиБ свободного места для архива и таблиц.

Повторный `make setup` проверяет SHA-256 файлов в `data/` и пропускает скачивание и распаковку, если всё на месте. Контрольные суммы лежат в [scripts/data.sha256](scripts/data.sha256).
