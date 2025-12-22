import cv2
import numpy as np
import sys
import os

# Добавляем корневую директорию для импорта конфига
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_CURRENT_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from config import VisionConfig, get_vision_config_dict

# Класс для обнаружения фишек на доске и определения их характеристик
class CheckersVision:
    def __init__(self, config=None):
        # MSER детектор для поиска связных компонент (потенциальных фишек)
        # delta=16 - разница в интенсивности, min_area/max_area - фильтр по размеру
        self.mser = cv2.MSER_create(
            delta=VisionConfig.MSER_DELTA,
            min_area=VisionConfig.MSER_MIN_AREA,
            max_area=VisionConfig.MSER_MAX_AREA
        )
        self.output_size = VisionConfig.OUTPUT_SIZE
        self.rotation_k = 0  # Параметр поворота доски (0=0, 2=180 градусов)

        # Словарь с конфигурацией детектора - параметры оптимизированы экспериментально
        self.config = get_vision_config_dict()
        if config: 
            self.config.update(config)

    def update_config(self, new_config):
        # Обновляем параметры детектора во время работы
        self.config.update(new_config)

    def set_rotation(self, k):
        # Устанавливаем угол поворота доски для правильной интерпретации координат
        self.rotation_k = k

    def process(self, image, corners):
        # Основной метод обработки кадра
        # corners - координаты углов доски в исходном кадре (для коррекции перспективы)
        if image is None or len(corners) != 4: 
            return image, []
        try:
            # Выравниваем перспективу для получения "прямой" доски 600x600
            warped = self._warp_perspective(image, corners)
            vis_img = warped.copy()
            # Переводим в оттенки серого и применяем гауссово размытие для уменьшения шума
            gray = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), (3, 3), 0)

            # MSER находит стабильные связные области - хороший способ для поиска однородных объектов
            regions, _ = self.mser.detectRegions(gray)
            candidates = []
            
            # Для каждого найденного региона определяем минимальный описывающий круг
            for p in regions:
                ((x, y), radius) = cv2.minEnclosingCircle(p)
                # Фильтруем по размеру - примерный размер фишки должен быть в диапазоне
                if self.config['min_radius'] < radius < self.config['max_radius']:
                    candidates.append(np.array([x, y]))

            # Кластеризуем близкие кандидаты в одну фишку
            detected_checkers = self._cluster_candidates(candidates)
            checkers_data = []

            for checker in detected_checkers:
                cx, cy = int(checker[0]), int(checker[1])
                
                # Проверяем, находится ли фишка в пределах допустимых границ доски
                if self.config['enable_board_check']:
                    margin = self.config['board_margin']
                    if cx < margin or cx > 600 - margin or cy < margin or cy > 600 - margin: 
                        continue

                # Анализируем цвет (белая/чёрная) и тип фишки (пешка/дамка)
                color, rank = self._analyze_piece_type(gray, cx, cy)

                # Преобразуем пиксельные координаты в шахматную нотацию (A1-H8)
                grid_pos = self._get_grid_position(cx, cy)

                # Пропускаем фишки, выходящие за границы доски
                if self.config['enable_board_check'] and grid_pos == "??": 
                    continue

                # Добавляем информацию о найденной фишке
                checkers_data.append({"pos": grid_pos, "coords": [cx, cy], "color": color, "rank": rank})

                # Рисуем обнаруженную фишку на визуализированном изображении
                main_color = (0, 255, 0) if color == "white" else (0, 0, 255)
                thickness = 4 if rank == "king" else 2
                cv2.circle(vis_img, (cx, cy), 18, main_color, thickness)

                # Для дамок добавляем дополнительное обозначение
                if rank == "king":
                    cv2.circle(vis_img, (cx, cy), 24, (0, 215, 255), 2)
                    cv2.putText(vis_img, "K", (cx + 10, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)

                # Центральная точка фишки
                cv2.circle(vis_img, (cx, cy), 2, (0, 255, 255), -1)

                # Отображаем шахматные координаты рядом с фишкой (для дебага)
                if self.config['show_labels']:
                    # Контурный текст для лучшей видимости
                    cv2.putText(vis_img, grid_pos, (cx - 15, cy - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                    cv2.putText(vis_img, grid_pos, (cx - 15, cy - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            # Рисуем сетку доски, если нужна визуализация
            if self.config['show_grid']: 
                self._draw_grid_lines(vis_img)
            
            return vis_img, checkers_data
        except Exception as e:
            print(f"Vision Error: {e}")
            return image, []

    def _analyze_piece_type(self, gray_img, x, y):
        # Определяет цвет фишки (белая/чёрная) и тип (пешка/дамка) по интенсивности пикселей
        # Алгоритм основан на разнице в яркости центра и периферии фишки
        h, w = gray_img.shape

        def get_avg(cx, cy, r):
            # Получаем среднюю интенсивность в квадратной области размером 2r x 2r
            roi = gray_img[max(0, cy - r):min(h, cy + r), max(0, cx - r):min(w, cx + r)]
            return np.mean(roi) if roi.size > 0 else 0

        def get_ring_avg(cx, cy, dist):
            # Усредняем значения в 4 точках на расстоянии dist от центра (по осям)
            r = self.config['ring_sample_radius']
            pts = [(0, dist), (0, -dist), (dist, 0), (-dist, 0)]
            return np.mean([get_avg(cx + dx, cy + dy, r) for dx, dy in pts])

        # Измеряем яркость на трёх "уровнях": центр, внутреннее кольцо, внешнее
        val_center = get_avg(x, y, self.config['center_ring_radius'])
        val_ring = get_ring_avg(x, y, self.config['inner_ring_distance'])
        val_body = get_ring_avg(x, y, self.config['outer_ring_distance'])

        # Логика распознавания:
        # Белая фишка: периферия светлее центра (светлая фишка на тёмном фоне)
        # Чёрная фишка: периферия темнее центра
        # Дамка определяется по разнице центра и кольца (более контрастная)
        if val_body > val_ring + self.config['white_threshold']:
            return "white", ("king" if val_center > val_ring + self.config['king_threshold'] else "man")
        elif val_body < val_ring - self.config['black_threshold']:
            return "black", ("king" if val_center < val_ring - self.config['king_threshold'] else "man")
        else:
            # Если не ясно по кольцам, судим по общей яркости
            return ("white" if val_body > 100 else "black"), "man"

    def _warp_perspective(self, img, corners):
        # Коррекция перспективы: преобразуем четырёхугольник углов в квадрат 600x600
        # Это нужно для нормализации положения доски относительно камеры
        src = np.float32(corners)
        dst = np.float32([[0, 0], [600, 0], [600, 600], [0, 600]])
        M = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(img, M, (600, 600))

    def _cluster_candidates(self, points):
        # Объединяем близкие кандидаты в один, чтобы избежать множественного обнаружения одной фишки
        # Простой метод - находим соседей в радиусе cluster_distance и усредняем их координаты
        if not points: 
            return []
        points = np.array(points)
        dist = self.config['cluster_distance']
        final, used = [], np.zeros(len(points), bool)
        
        for i in range(len(points)):
            if used[i]: 
                continue
            # Находим все точки, находящиеся ближе чем dist пикселей
            neighbors = np.where(np.linalg.norm(points - points[i], axis=1) < dist)[0]
            if len(neighbors) >= 1:
                # Усредняем соседей и добавляем результат
                final.append(np.mean(points[neighbors], axis=0))
                used[neighbors] = True
        return final

    def _get_grid_position(self, x, y):
        # Преобразуем пиксельные координаты в шахматную нотацию
        # Доска 600x600 разделена на 8x8 ячеек по 75 пикселей каждая
        col, row = int(x // 75), int(y // 75)

        # Проверяем, находится ли точка в пределах доски
        if not (0 <= col < 8 and 0 <= row < 8):
            return "??"

        # Учитываем поворот доски для правильной интерпретации координат
        if self.rotation_k == 2:  # 180 градусов - чёрные внизу
            char_col = "ABCDEFGH"[7 - col]  # A-H переворачиваются в H-A
            char_row = row + 1              # Нумерация с 1 (вместо 0)
        else:  # 0 градусов - белые внизу (стандартный вид)
            char_col = "ABCDEFGH"[col]
            char_row = 8 - row

        return f"{char_col}{char_row}"

    def _draw_grid_lines(self, img):
        # Рисуем сетку 8x8 для визуализации и отладки
        for i in range(1, 8):
            cv2.line(img, (i * 75, 0), (i * 75, 600), (255, 255, 255), 1)
            cv2.line(img, (0, i * 75), (600, i * 75), (255, 255, 255), 1)

        # Добавляем буквы (A-H) и цифры (1-8) по краям доски
        for i in range(8):
            if self.rotation_k == 2:
                lbl_x = "ABCDEFGH"[7 - i]
                lbl_y = str(i + 1)
            else:
                lbl_x = "ABCDEFGH"[i]
                lbl_y = str(8 - i)

            cv2.putText(img, lbl_x, (i * 75 + 30, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            cv2.putText(img, lbl_y, (5, i * 75 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)