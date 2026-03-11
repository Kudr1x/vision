import cv2
import numpy as np
import os
import time
import threading
import json
import sys
import copy
from threading import Lock
from datetime import datetime

import config
from .vision import CheckersVision
from .mapper import BoardMapper

# Импортируем конфигурацию
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from config import (
    TEST_PHOTO_DIR, MODEL_PATH, CameraConfig, AutoGameConfig,
    BoardConfig, VisionConfig
)

# Попытаемся загрузить AI и логику игры
try:
    if _ROOT_DIR not in sys.path:
        sys.path.append(_ROOT_DIR)
    from checkers_ai.game import CheckersGame
    from checkers_ai.play import CheckersAI
except ImportError:
    print("CRITICAL WARNING: AI/Game modules not found. Validation disabled.")
    CheckersGame = None
    CheckersAI = None


def convert_vision_to_board(vision_data):
    # Преобразуем данные с камеры (список фишек) в матрицу 8x8 для AI
    # Кодирование: 1 = белая пешка, 2 = белая дамка, -1 = чёрная пешка, -2 = чёрная дамка
    board = np.zeros((8, 8))
    for piece in vision_data:
        cx, cy = piece['coords']
        c, r = int(cx // 75), int(cy // 75)  # Преобразуем пиксели в индексы ячеек
        if 0 <= c < 8 and 0 <= r < 8:
            # Базовое значение: 1 для белых, -1 для чёрных
            val = 1 if piece['color'] == 'white' else -1
            # Дамки обозначаются двойным значением
            if piece['rank'] == 'king': 
                val *= 2
            board[r, c] = val
    return board


class CameraSystem:
    def __init__(self):
        # === Камера и захват видео ===
        self.cap = None  # OpenCV видео-захват объект
        self.lock = Lock()  # Мьютекс для потокобезопасного доступа
        self.running = False  # Флаг работы основного цикла
        self.thread = None  # Поток обработки видео

        # Параметры источника видео
        self.cam_id = CameraConfig.DEFAULT_CAMERA_ID
        self.target_fps = CameraConfig.DEFAULT_FPS
        self.use_static_file = CameraConfig.USE_STATIC_FILE
        self.static_filename = CameraConfig.DEFAULT_STATIC_FILENAME
        self.test_photo_folder = TEST_PHOTO_DIR

        # === Кадры и данные ===
        self.roi_points = []  # Region of Interest - углы доски на исходном кадре
        self.raw_frame = np.zeros((CameraConfig.VIDEO_HEIGHT, CameraConfig.VIDEO_WIDTH, 3), dtype=np.uint8)
        self.processed_frame = np.zeros((600, 600, 3), dtype=np.uint8)  # Обработанный кадр
        self.last_data = []  # Последние данные об обнаруженных фишках

        # === Статистика ===
        self.stats = {
            'white_count': 0, 'black_count': 0,
            'status': 'IDLE', 'error': '', 'fps': 0
        }
        self.last_process_time = time.time()

        # === Компоненты обработки видения и преобразование координат ===
        self.vision = CheckersVision()  # Объект компьютерного зрения
        self.mapper = BoardMapper()  # Преобразователь координат

        # === AI и логика игры ===
        self.ai = None
        self.game_logic = None
        self._init_ai()

        # === Режим автоматической игры ===
        self.auto_active = False  # Включена ли автоматическая игра
        self.ai_color = AutoGameConfig.DEFAULT_AI_COLOR
        self.human_color = -self.ai_color
        self.game_state = "IDLE"  # Состояние игры: IDLE, AI_THINKING, WAITING_FOR_HUMAN

        # === Отслеживание стабильности доски ===
        self.board_stable_start = 0  # Время, когда доска стала стабильной
        self.prev_board_frame = None
        self.latest_move_data = None

    def _init_ai(self):
        # Инициализируем AI и логику игры, если доступны
        try:
            if CheckersGame:
                self.game_logic = CheckersGame()
                if os.path.exists(MODEL_PATH):
                    self.ai = CheckersAI(MODEL_PATH, self.game_logic)
                    print(f"AI Model loaded: {MODEL_PATH}")
                else:
                    self.ai = None
        except Exception as e:
            print(f"AI Init Error: {e}")
            self.ai = None

    def start(self):
        # Запускаем основной цикл обработки видео в отдельном потоке
        if self.running: 
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        # Останавливаем цикл обработки и закрываем видео-захват
        self.running = False
        if self.thread: 
            self.thread.join()
        if self.cap: 
            self.cap.release()

    def update_config(self, cam_id, fps, filename, mode):
        # Обновляем конфигурацию источника видео (камера или статическое изображение)
        with self.lock:
            self.target_fps = max(1, fps)
            self.static_filename = filename
            was_static = self.use_static_file
            self.use_static_file = (mode == 'static')
            # Если переключились со статического режима на поток, закрываем старый захват
            if mode == 'stream':
                if was_static or cam_id != self.cam_id:
                    if self.cap: 
                        self.cap.release()
                    self.cap = None
            self.cam_id = cam_id

    def set_roi(self, points):
        # Устанавливаем область интереса (углы доски) под мьютексом для безопасности потоков
        with self.lock: 
            self.roi_points = points

    def update_rotation(self, k):
        # Обновляем поворот доски как в преобразователе координат, так и в зрении
        with self.lock:
            self.mapper.set_rotation(k)
            self.vision.set_rotation(k)
            print(f"Rotation updated to: {k * 90} degrees")

    def get_stats(self):
        # Получаем текущую статистику (копия, чтобы избежать гонки потоков)
        with self.lock: 
            return self.stats.copy()

    def get_vision_settings(self):
        # Получаем текущие параметры детектора видения
        with self.lock: 
            return self.vision.config.copy()

    def update_vision_settings(self, settings):
        # Обновляем параметры детектора видения
        with self.lock: 
            self.vision.update_config(settings)

    def save_snapshot(self):
        # Сохраняем текущий кадр (исходный и обработанный) для анализа/отладки
        with self.lock:
            snap_dir = os.path.join(config._PROJECT_ROOT, 'data', 'snapshots')
            os.makedirs(snap_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            raw_path = os.path.join(snap_dir, f"snapshot_raw_{timestamp}.jpg")
            proc_path = os.path.join(snap_dir, f"snapshot_processed_{timestamp}.jpg")
            cv2.imwrite(raw_path, self.raw_frame)
            cv2.imwrite(proc_path, self.processed_frame)
            return raw_path, proc_path

    def export_data(self):
        # Зарезервировано для будущей функции экспорта данных
        return "disabled"

    def set_auto_mode(self, active, color):
        # Включаем/отключаем режим автоматической игры и синхронизируем состояние доски с AI
        with self.lock:
            self.auto_active = active
            self.ai_color = int(color)
            self.human_color = -self.ai_color

            if active:
                # Определяем, кто ходит первым
                self.game_state = "AI_THINKING" if self.ai_color == 1 else "WAITING_FOR_HUMAN"
                self.stats['error'] = ""

                if self.game_logic:
                    # Синхронизируем состояние доски из камеры с AI
                    raw_board = convert_vision_to_board(self.last_data)
                    aligned_board = self.mapper.get_ai_board(raw_board)
                    self.game_logic.board = np.copy(aligned_board)
                    print(f"Auto Mode START. Board Synced.")

                # Сбрасываем отслеживание изменений доски
                self.prev_board_frame = None
                self.board_stable_start = 0
            else:
                # Выключаем режим
                self.game_state = "IDLE"
                self.stats['error'] = ""

    def get_latest_move(self):
        # Получаем последний рассчитанный ход AI
        with self.lock: 
            return self.latest_move_data

    def _validate_human_move_against_rules(self, camera_board_aligned):
        """
        Оптимизированная проверка: вместо симуляции ВСЕХ ходов,
        сначала ищем подходящие по координатам start -> end.
        """
        if not self.game_logic:
            return True, None

        # Получаем все легальные ходы
        legal_moves = self.game_logic.get_valid_moves(self.human_color)
        if not legal_moves:
            return False, "NO LEGAL MOVES"

        # 1. АНАЛИЗ РАЗНИЦЫ (DIFFERENCE ANALYSIS)
        # Находим координаты, где фишка исчезла (start) и где появилась (end)
        # Это мгновенная операция (64 сравнения чисел), в отличие от симуляции игры
        current_board = self.game_logic.board
        diff_starts = []
        diff_ends = []

        for r in range(8):
            for c in range(8):
                old_val = current_board[r, c]
                new_val = camera_board_aligned[r, c]

                if old_val == new_val:
                    continue

                # Фишка исчезла: была моя фигура, стал 0
                if new_val == 0 and np.sign(old_val) == np.sign(self.human_color):
                    diff_starts.append((r, c))

                # Фишка появилась: был 0, стала моя фигура
                elif old_val == 0 and np.sign(new_val) == np.sign(self.human_color):
                    diff_ends.append((r, c))

        # 2. ФИЛЬТРАЦИЯ (FILTERING)
        # Выбираем из легальных ходов только те, которые начинаются и заканчиваются
        # в обнаруженных точках изменения.
        candidates = []
        for move in legal_moves:
            m_start = move[0]
            m_end = move[-1]

            # Ход подходит, если его начало совпадает с исчезнувшей фишкой,
            # а конец - с появившейся
            if m_start in diff_starts and m_end in diff_ends:
                candidates.append(move)

        # 3. ТОЧЕЧНАЯ ПРОВЕРКА (TARGETED CHECK)
        # Симулируем только отобранные ходы (обычно это всего 1 ход)
        # Это проверяет правильность взятий (исчезли ли срубленные фишки)
        for move in candidates:
            temp_game = CheckersGame()
            temp_game.board = np.copy(self.game_logic.board)
            temp_game.make_move(move)

            if np.array_equal(temp_game.board, camera_board_aligned):
                return True, move

        return False, "RULE VIOLATION"

    def _process_auto_logic(self, p_data):
        # Основная логика автоматической игры: обнаруживаем ходы человека и рассчитываем ходы AI
        curr_raw = convert_vision_to_board(p_data)

        # Отслеживаем стабильность доски (чтобы отличить реальный ход от колебаний камеры)
        is_stable = False
        if self.prev_board_frame is not None and np.array_equal(curr_raw, self.prev_board_frame):
            # Если состояние стабильно, начинаем отсчёт
            if self.board_stable_start == 0:
                self.board_stable_start = time.time()
            # Проверяем, достаточно ли долго состояние было стабильным (1.5 сек)
            elif time.time() - self.board_stable_start > AutoGameConfig.BOARD_STABILITY_TIME:
                is_stable = True
        else:
            # Если заметили изменение, сбрасываем таймер
            self.board_stable_start = time.time()

        self.prev_board_frame = curr_raw.copy()

        # === СОСТОЯНИЕ: Ожидание хода человека ===
        if self.game_state == "WAITING_FOR_HUMAN":
            self.stats['status'] = "WAIT HUMAN..."

            if is_stable and self.game_logic:
                # Преобразуем доску в координаты AI
                curr_aligned = self.mapper.get_ai_board(curr_raw)

                # Если ничего не изменилось, продолжаем ждать
                if np.array_equal(curr_aligned, self.game_logic.board):
                    return

                print("Validating move...")
                is_valid, result = self._validate_human_move_against_rules(curr_aligned)

                if is_valid:
                    print(f"Human move accepted.")
                    self.stats['error'] = ""
                    self.game_logic.make_move(result)
                    self.game_state = "AI_THINKING"
                # else:
                    # print(f"INVALID MOVE DETECTED: {result}")
                    # self.stats['error'] = f"INVALID: {result}"
                    # self.stats['status'] = "INVALID MOVE"

        # === СОСТОЯНИЕ: AI считает свой ход ===
        elif self.game_state == "AI_THINKING":
            self.stats['status'] = "AI THINKING..."
            if not self.ai: 
                return

            try:
                best_move = self.ai.get_best_move(self.game_logic.board, self.ai_color)

                if best_move:
                    # Извлекаем начальную и конечную позицию хода
                    start, end = best_move[0], best_move[-1]
                    self.game_logic.make_move(best_move)

                    # Преобразуем координаты AI обратно в координаты камеры
                    real_start, real_end = self.mapper.invert_move_coords(start, end)

                    # Преобразуем в шахматную нотацию для отображения
                    str_start = self.mapper.get_notation(real_start[0], real_start[1])
                    str_end = self.mapper.get_notation(real_end[0], real_end[1])
                    notation = f"{str_start} -> {str_end}"

                    # Сохраняем ход для отправки по сети
                    self.latest_move_data = {
                        "move_notation": notation,
                        "timestamp": time.time(),
                        "coords": [real_start, real_end]
                    }
                    print(f"AI Move: {notation}")

                    # Переходим к ожиданию хода человека
                    self.game_state = "WAITING_FOR_HUMAN"
                    self.board_stable_start = time.time()
                else:
                    # Если ходов нет - конец игры
                    self.stats['status'] = "GAME OVER"
                    self.auto_active = False
            except Exception as e:
                print(f"AI Error: {e}")
                self.auto_active = False

    def ask_ai_for_move(self, player_color=1):
        # Ручной запрос рекомендации хода AI (без автоматической игры)
        if not self.ai: 
            return {"error": "AI not loaded"}

        with self.lock:
            current_data = self.last_data
        raw_board = convert_vision_to_board(current_data)
        ai_board = self.mapper.get_ai_board(raw_board)

        try:
            start_time = time.time()
            best_move = self.ai.get_best_move(ai_board, player_color)
            calc_time = round(time.time() - start_time, 2)  # Время расчёта в секундах

            if best_move:
                start, end = best_move[0], best_move[-1]
                real_start, real_end = self.mapper.invert_move_coords(start, end)

                str_start = self.mapper.get_notation(real_start[0], real_start[1])
                str_end = self.mapper.get_notation(real_end[0], real_end[1])
                notation = f"{str_start} -> {str_end}"

                return {
                    "status": "success",
                    "move_coords": [real_start, real_end],
                    "move_notation": notation,
                    "calc_time": calc_time
                }
            return {"status": "no_move_found", "message": "No moves"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _update_stats(self, data):
        # Обновляем статистику: количество фишек, FPS, текущее состояние
        white = sum(1 for c in data if c['color'] == 'white')
        black = sum(1 for c in data if c['color'] == 'black')

        # Определяем статус в зависимости от режима работы
        status_txt = "MANUAL"
        if self.auto_active:
            if self.stats.get('error'):
                status_txt = "ERROR"
            else:
                status_txt = f"{self.stats.get('status', 'AUTO')}"

        self.stats.update({
            'white_count': white, 'black_count': black, 'total': len(data),
            'fps': round(1.0 / (time.time() - self.last_process_time + 0.001), 1),
            'status': status_txt
        })
        self.last_process_time = time.time()

    def _loop(self):
        # Основной цикл обработки видео - работает в отдельном потоке
        frame_counter = 0
        while self.running:
            start_time = time.time()
            frame = None

            # === Источник видео ===
            if self.use_static_file:
                # Режим статического изображения (для тестирования)
                full_path = os.path.join(self.test_photo_folder, self.static_filename)
                if os.path.exists(full_path):
                    frame = cv2.imread(full_path)
                else:
                    frame = np.zeros((600, 800, 3), np.uint8)
            else:
                # Режим захвата с камеры
                if self.cap is None or not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(self.cam_id, cv2.CAP_ANY)
                    if self.cap.isOpened():
                        # Устанавливаем разрешение и кодек
                        self.cap.set(3, CameraConfig.VIDEO_WIDTH)
                        self.cap.set(4, CameraConfig.VIDEO_HEIGHT)
                        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*CameraConfig.VIDEO_CODEC))
                    else:
                        time.sleep(1)
                        continue
                ret, frame = self.cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

            frame_counter += 1
            with self.lock:
                self.raw_frame = frame.copy()
                roi = self.roi_points.copy()

            # Пропускаем кадры для оптимизации: в авто режиме обрабатываем чаще
            skip_rate = AutoGameConfig.AUTO_MODE_SKIP_RATE if self.auto_active else AutoGameConfig.MANUAL_MODE_SKIP_RATE
            should_process = (frame_counter % skip_rate == 0)

            # === Обработка, если определена область интереса ===
            if len(roi) == 4 and should_process:
                # Обрабатываем кадр через детектор видения
                p_frame, p_data = self.vision.process(frame, roi)
                with self.lock:
                    self.processed_frame = p_frame
                    self.last_data = p_data
                    self._update_stats(p_data)
                    # Если включен авто режим, обрабатываем логику игры
                    if self.auto_active:
                        self._process_auto_logic(p_data)
            elif len(roi) != 4:
                # Если ROI не задана, показываем чёрный экран
                with self.lock:
                    self.processed_frame = np.zeros((600, 600, 3), np.uint8)

            # === Регуляция FPS ===
            elapsed = time.time() - start_time
            wait = (1.0 / self.target_fps) - elapsed
            if wait > 0:
                time.sleep(wait)