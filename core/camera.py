import cv2
import numpy as np
import os
import time
import threading
import json
from threading import Lock
from datetime import datetime

# Импорт наших новых модулей из той же папки
from .vision import CheckersVision
from .mapper import BoardMapper

# Настройка путей относительно папки core
CORE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CORE_DIR)  # На уровень выше (корень проекта)
TEST_PHOTO_DIR = os.path.join(ROOT_DIR, 'data', 'test_photos')
MODEL_PATH = os.path.join(ROOT_DIR, 'checkers_ai', 'tars', 'little', 'model_iter_500.tar')

# Пытаемся импортировать AI (должен лежать в корне проекта)
try:
    # Добавляем корень в sys.path, если запуск идет не из корня
    import sys

    if ROOT_DIR not in sys.path:
        sys.path.append(ROOT_DIR)

    from checkers_ai.game import CheckersGame
    from checkers_ai.play import CheckersAI
except ImportError:
    print("AI Module not found. Running in Vision-only mode.")
    CheckersGame = None
    CheckersAI = None


# Вспомогательная функция
def convert_vision_to_board(vision_data):
    board = np.zeros((8, 8))
    for piece in vision_data:
        cx, cy = piece['coords']
        c, r = int(cx // 75), int(cy // 75)
        if 0 <= c < 8 and 0 <= r < 8:
            val = 1 if piece['color'] == 'white' else -1
            if piece['rank'] == 'king': val *= 2
            board[r, c] = val
    return board


class CameraSystem:
    def __init__(self):
        self.cap = None
        self.lock = Lock()
        self.running = False
        self.thread = None

        self.cam_id = 0
        self.target_fps = 10
        self.use_static_file = False
        self.static_filename = "1.png"
        self.test_photo_folder = TEST_PHOTO_DIR

        self.roi_points = []
        self.raw_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.processed_frame = np.zeros((600, 600, 3), dtype=np.uint8)
        self.last_data = []

        self.stats = {'white_count': 0, 'black_count': 0, 'total': 0, 'fps': 0, 'status': 'IDLE'}
        self.last_process_time = time.time()

        # Инициализация подсистем
        self.vision = CheckersVision()
        self.mapper = BoardMapper()

        # Инициализация AI
        self.ai = None
        self._init_ai()

        # Состояние игры
        self.auto_active = False
        self.ai_color = 1
        self.game_state = "IDLE"

        self.board_stable_start = 0
        self.prev_board_frame = None
        self.last_ai_board_state = None
        self.latest_move_data = None

    def _init_ai(self):
        try:
            if CheckersGame:
                self.game_logic = CheckersGame()
                if os.path.exists(MODEL_PATH):
                    self.ai = CheckersAI(MODEL_PATH, self.game_logic)
                    print(f"AI Model loaded: {MODEL_PATH}")
                else:
                    print(f"AI Model file missing at: {MODEL_PATH}")
                    self.ai = None
        except Exception as e:
            print(f"AI Init Error: {e}")
            self.ai = None

    def start(self):
        if self.running: return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread: self.thread.join()
        if self.cap: self.cap.release()

    def update_config(self, cam_id, fps, filename, mode):
        with self.lock:
            self.target_fps = max(1, fps)
            self.static_filename = filename
            was_static = self.use_static_file
            self.use_static_file = (mode == 'static')
            if mode == 'stream':
                if was_static or cam_id != self.cam_id:
                    if self.cap: self.cap.release(); self.cap = None
            self.cam_id = cam_id

    def set_roi(self, points):
        with self.lock: self.roi_points = points

    def update_rotation(self, k):
        with self.lock: self.mapper.set_rotation(k)

    def get_stats(self):
        with self.lock: return self.stats.copy()

    def get_vision_settings(self):
        with self.lock: return self.vision.config.copy()

    def update_vision_settings(self, settings):
        with self.lock: self.vision.update_config(settings)

    def save_snapshot(self):
        with self.lock:
            # Создаем папку для снимков, если нет
            snap_dir = os.path.join(ROOT_DIR, 'data', 'snapshots')
            os.makedirs(snap_dir, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            raw_path = os.path.join(snap_dir, f"snapshot_raw_{timestamp}.jpg")
            proc_path = os.path.join(snap_dir, f"snapshot_processed_{timestamp}.jpg")

            cv2.imwrite(raw_path, self.raw_frame)
            cv2.imwrite(proc_path, self.processed_frame)
            return raw_path, proc_path

    def export_data(self):
        with self.lock:
            snap_dir = os.path.join(ROOT_DIR, 'data', 'snapshots')
            os.makedirs(snap_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(snap_dir, f"checkers_data_{timestamp}.json")

            data = {
                'timestamp': timestamp,
                'checkers': self.last_data,
                'stats': self.stats,
                'settings': self.vision.config
            }
            with open(filename, 'w') as f:
                json.dump(data, f, indent=2)
            return filename

    def set_auto_mode(self, active, color):
        with self.lock:
            self.auto_active = active
            self.ai_color = int(color)
            if active:
                self.game_state = "AI_THINKING" if self.ai_color == 1 else "WAITING_FOR_HUMAN"
                self.prev_board_frame = None
                self.board_stable_start = 0
                self.last_ai_board_state = None
                print(f"Auto Mode: ON. Color: {self.ai_color}. State: {self.game_state}")
            else:
                self.game_state = "IDLE"
                print("Auto Mode: OFF")

    def get_latest_move(self):
        with self.lock: return self.latest_move_data

    def ask_ai_for_move(self, player_color=1):
        if not self.ai: return {"error": "AI not loaded"}
        with self.lock:
            current_data = self.last_data

        raw_board = convert_vision_to_board(current_data)
        ai_board = self.mapper.get_ai_board(raw_board)

        try:
            start_time = time.time()
            best_move = self.ai.get_best_move(ai_board, player_color)
            calc_time = round(time.time() - start_time, 2)

            if best_move:
                start, end = best_move[0], best_move[-1]
                real_start, real_end = self.mapper.invert_move_coords(start, end)

                def pos_str(r, c): return f"{'ABCDEFGH'[c]}{8 - r}"

                notation = f"{pos_str(*real_start)} -> {pos_str(*real_end)}"

                return {
                    "status": "success",
                    "move_coords": [real_start, real_end],
                    "move_notation": notation,
                    "player": "White" if player_color == 1 else "Black",
                    "calc_time": calc_time
                }
            return {"status": "no_move_found", "message": "No moves"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _process_auto_logic(self, p_data):
        curr_board = convert_vision_to_board(p_data)

        # Логика стабилизации: ждем 2 секунды идентичной картинки
        is_stable = False
        if self.prev_board_frame is not None and np.array_equal(curr_board, self.prev_board_frame):
            if self.board_stable_start == 0:
                self.board_stable_start = time.time()
            elif time.time() - self.board_stable_start > 2.0:
                is_stable = True
        else:
            self.board_stable_start = time.time()

        self.prev_board_frame = curr_board.copy()

        if self.game_state == "WAITING_FOR_HUMAN":
            self.stats['status'] = "WAIT HUMAN..." if not is_stable else "WAIT MOVE..."
            if is_stable:
                if self.last_ai_board_state is not None:
                    if np.array_equal(curr_board, self.last_ai_board_state):
                        return  # Человек еще не сходил

                # Доска стабильна и отличается от того, как сходил AI -> значит человек сходил
                print("Human move detected. Switch to AI.")
                self.game_state = "AI_THINKING"

        elif self.game_state == "AI_THINKING":
            self.stats['status'] = "AI THINKING..."
            if not self.ai: return

            self.last_ai_board_state = curr_board.copy()
            ai_board = self.mapper.get_ai_board(curr_board)
            try:
                best_move = self.ai.get_best_move(ai_board, self.ai_color)

                if best_move:
                    start, end = best_move[0], best_move[-1]
                    real_start, real_end = self.mapper.invert_move_coords(start, end)

                    def pos_s(r, c):
                        return f"{'ABCDEFGH'[c]}{8 - r}"

                    notation = f"{pos_s(*real_start)} -> {pos_s(*real_end)}"

                    self.latest_move_data = {
                        "move_notation": notation,
                        "timestamp": time.time(),
                        "coords": [real_start, real_end]
                    }
                    print(f"AI Move: {notation}")
                    self.game_state = "WAITING_FOR_HUMAN"
                    self.board_stable_start = time.time()  # Сброс таймера
                else:
                    self.stats['status'] = "NO MOVES / WIN"
                    self.auto_active = False
            except Exception as e:
                print(f"AI Error: {e}")
                self.auto_active = False

    def _update_stats(self, data):
        white = sum(1 for c in data if c['color'] == 'white')
        black = sum(1 for c in data if c['color'] == 'black')

        status_txt = "MANUAL"
        if self.auto_active:
            status_txt = f"{self.stats.get('status', 'AUTO')}"

        self.stats.update({
            'white_count': white, 'black_count': black, 'total': len(data),
            'fps': round(1.0 / (time.time() - self.last_process_time + 0.001), 1),
            'status': status_txt
        })
        self.last_process_time = time.time()

    def _loop(self):
        frame_counter = 0
        while self.running:
            start_time = time.time()
            frame = None

            if self.use_static_file:
                full_path = os.path.join(self.test_photo_folder, self.static_filename)
                if os.path.exists(full_path):
                    frame = cv2.imread(full_path)
                else:
                    frame = np.zeros((600, 800, 3), np.uint8)
                    cv2.putText(frame, "FILE NOT FOUND", (10, 50), 0, 1, (0, 0, 255), 2)
            else:
                if self.cap is None or not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(self.cam_id, cv2.CAP_ANY)
                    if self.cap.isOpened():
                        self.cap.set(3, 640)
                        self.cap.set(4, 480)
                        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*'MJPG'))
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

            skip_rate = 2 if self.auto_active else 4
            should_process = (frame_counter % skip_rate == 0)

            if len(roi) == 4:
                if should_process:
                    p_frame, p_data = self.vision.process(frame, roi)
                    with self.lock:
                        self.processed_frame = p_frame
                        self.last_data = p_data
                        self._update_stats(p_data)
                        if self.auto_active:
                            self._process_auto_logic(p_data)
            else:
                blank = np.zeros((600, 600, 3), np.uint8)
                cv2.putText(blank, "WAITING FOR ROI", (180, 300), 0, 1, (100, 100, 100), 2)
                with self.lock:
                    self.processed_frame = blank

            elapsed = time.time() - start_time
            wait = (1.0 / self.target_fps) - elapsed
            if wait > 0: time.sleep(wait)