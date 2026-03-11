import cv2
import numpy as np
import os
from config import TEST_PHOTO_DIR


def demo_merging_process():
    # Проверяем наличие папки
    if not os.path.exists(TEST_PHOTO_DIR):
        print(f"Папка {TEST_PHOTO_DIR} не найдена.")
        return

    # Берем первое фото
    files = sorted([f for f in os.listdir(TEST_PHOTO_DIR) if f.endswith(('.png', '.jpg'))])
    if not files:
        print("Нет фото для демонстрации.")
        return

    img_path = os.path.join(TEST_PHOTO_DIR, files[0])  # Используем 1.png
    img = cv2.imread(img_path)

    # Подготовка (Gray + Blur)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    cv2.namedWindow('Merging Demo', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Merging Demo', 800, 600)

    def nothing(x):
        pass

    # Ползунок уровня воды
    cv2.createTrackbar('Water Level', 'Merging Demo', 50, 255, nothing)

    # Генерируем фиксированную палитру цветов (чтобы цвета не мелькали)
    # 10000 случайных цветов должно хватить
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(10000, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]  # Фон всегда черный

    print("Двигайте ползунок, чтобы увидеть, как регионы (цвета) сливаются!")

    while True:
        level = cv2.getTrackbarPos('Water Level', 'Merging Demo')

        # 1. Бинаризация (Заливаем воду до уровня level)
        # Все, что темнее level, становится "сушей" (объектом)
        _, binary = cv2.threshold(gray, level, 255, cv2.THRESH_BINARY_INV)

        # 2. Поиск компонент (Labeling)
        # Алгоритм находит все изолированные острова
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

        # 3. Раскраска
        # Создаем цветную карту: берем цвет из палитры по индексу метки (label)
        # labels - это матрица, где каждый пиксель имеет номер своего острова (0, 1, 2...)
        colored_map = colors[labels % len(colors)]

        # Добавляем текст
        vis = colored_map.astype(np.uint8)
        cv2.putText(vis, f"Threshold: {level}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(vis, f"Islands count: {num_labels - 1}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow('Merging Demo', vis)

        key = cv2.waitKey(30) & 0xFF
        if key == 27: break  # ESC

    cv2.destroyAllWindows()


if __name__ == "__main__":
    demo_merging_process()