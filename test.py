import cv2
import numpy as np
import time
import os
from core.vision import CheckersVision


def benchmark_full_pipeline(image_path, iterations=100):
    if not os.path.exists(image_path):
        print(f"Файл {image_path} не найден!")
        return

    # Загружаем реальное фото (обычно 640x480 или 1280x720)
    raw_img = cv2.imread(image_path)
    h, w = raw_img.shape[:2]

    # Имитируем реальные углы, которые выбирает пользователь для ROI
    # (Доска занимает центральную часть кадра)
    corners = np.array([
        [w * 0.1, h * 0.1], [w * 0.9, h * 0.1],
        [w * 0.9, h * 0.9], [w * 0.1, h * 0.9]
    ], dtype=np.float32)

    vision = CheckersVision()

    print(f"--- ROI + MSER Benchmark ---")
    print(f"Исходное разрешение: {w}x{h}")
    print(f"Целевой ROI: 600x600")
    print(f"Детекция MSER: 300x300 (оптимизировано)")

    # Прогрев
    for _ in range(10):
        vision.process(raw_img, corners)

    latencies = []

    print(f"Запуск {iterations} итераций...")
    start_total = time.perf_counter()

    for i in range(iterations):
        t0 = time.perf_counter()

        # ПОЛНЫЙ ЦИКЛ: Warp -> Gray -> Blur -> Resize -> MSER -> Analyze -> Draw
        processed_img, data = vision.process(raw_img, corners)

        t1 = time.perf_counter()
        latencies.append(t1 - t0)

    total_duration = time.perf_counter() - start_total
    avg_ms = np.mean(latencies) * 1000
    fps = 1000 / avg_ms

    print("-" * 40)
    print(f"Найдено шашек на последнем кадре: {len(data)}")
    print(f"Среднее время (Latency): {avg_ms:.2f} ms")
    print(f"Производительность:      {fps:.2f} FPS")
    print(f"Общее время теста:       {total_duration:.2f} s")
    print("-" * 40)

    # Детальный анализ для Raspberry Pi
    if avg_ms > 100:
        print("ВНИМАНИЕ: Задержка > 100мс. ROI будет заметно отставать.")
    elif avg_ms < 33:
        print("ОТЛИЧНО: Алгоритм быстрее 30 FPS. Лагов не будет.")


if __name__ == "__main__":
    # Укажите путь к вашему реальному фото доски
    PATH_TO_IMG = "data/snapshots/snapshot_raw_20251224_152910.jpg"
    benchmark_full_pipeline(PATH_TO_IMG, iterations=100)
