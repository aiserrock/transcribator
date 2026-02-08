# Transcribator

Оффлайн транскрибация видео и аудио в SRT, оптимизированная для Apple Silicon (M3 Pro). Использует `faster-whisper`.

## Запуск

Для работы требуется Python 3.8+ и установленные зависимости:
```bash
pip install faster-whisper tqdm
```

### Пример использования:
```bash
python main.py video.mp4 -p turbo
```

## Параметры
- `input`: путь к видео или аудио файлу.
- `-p`, `--preset`: выбор пресета (по умолчанию `standard`).
- `--lang`: код языка (по умолчанию `ru`).
- `--model`: переопределить модель пресета.
- `--beam`: переопределить размер beam search.

## Пресеты

| Пресет | Модель | Beam | Описание |
| :--- | :--- | :--- | :--- |
| **flash** | tiny | 1 | Мгновенная проверка, низкое качество |
| **rapid** | base | 1 | Быстрое сканирование, базовое качество |
| **turbo** | large-v3-turbo | 1 | Быстрый черновик, хорошее качество |
| **chapters** | small | 1 | Блоки текста для разделения на главы (ChatGPT) |
| **standard** | small | 3 | Стандартные субтитры (по умолчанию) |
| **balanced** | medium | 1 | Средняя модель, одиночный beam |
| **detailed** | medium | 3 | Средняя модель, стабильное качество |
| **quality** | large-v3-turbo | 3 | Turbo large, тройной beam |
| **heavy** | large-v3-turbo | 5 | Turbo large, максимальный beam |
| **precise** | large-v3 | 5 | Максимальная точность (large-v3) |
