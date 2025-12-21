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

# Импорт локальных модулей
from .vision import CheckersVision
from .mapper import BoardMapper

# === НАСТРОЙКА ПУТЕЙ ===
CURRENT_FILE = os.path.abspath(__file__)
CORE_DIR = os.path.dirname(CURRENT_FILE)
ROOT_DIR = os.path.dirname(CORE_DIR)
TEST_PHOTO_DIR = os.path.join(ROOT_DIR, 'data', 'test_photos')
MODEL_PATH = os.path.join(ROOT_DIR, 'checkers_ai', 'tars', 'little', 'model_iter_500.tar')

# Импорт игровой логики
try:
    if ROOT_DIR not in sys.path:
        sys.path.append(ROOT_DIR)
    from checkers_ai.game import CheckersGame
    from checkers_ai.play import CheckersAI
except ImportError:
    print("CRITICAL WARNING: AI/Game modules not found. Validation disabled.")
    CheckersGame = None
    CheckersAI = None


def convert_vision_to_board(vision_data):
    """Превращает JSON от зрения в матрицу 8x8"""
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

        self.stats = {
            'white_count': 0, 'black_count': 0,
            'status': 'IDLE', 'error': '', 'fps': 0
        }
        self.last_process_time = time.time()

        self.vision = CheckersVision()
        self.mapper = BoardMapper()

        self.ai = None
        self.game_logic = None
        self._init_ai()

        self.auto_active = False
        self.ai_color = 1
        self.human_color = -1
        self.game_state = "IDLE"

        self.board_stable_start = 0
        self.prev_board_frame = None
        self.latest_move_data = None

    def _init_ai(self):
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
        with self.lock:
            # Обновляем и маппер (для нотации), и зрение (для меток)
            self.mapper.set_rotation(k)
            self.vision.set_rotation(k)
            print(f"Rotation updated to: {k * 90} degrees")

    def get_stats(self):
        with self.lock: return self.stats.copy()

    def get_vision_settings(self):
        with self.lock: return self.vision.config.copy()

    def update_vision_settings(self, settings):
        with self.lock: self.vision.update_config(settings)

    def save_snapshot(self):
        with self.lock:
            snap_dir = os.path.join(ROOT_DIR, 'data', 'snapshots')
            os.makedirs(snap_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            raw_path = os.path.join(snap_dir, f"snapshot_raw_{timestamp}.jpg")
            proc_path = os.path.join(snap_dir, f"snapshot_processed_{timestamp}.jpg")
            cv2.imwrite(raw_path, self.raw_frame)
            cv2.imwrite(proc_path, self.processed_frame)
            return raw_path, proc_path

    def export_data(self):
        return "disabled"

    def set_auto_mode(self, active, color):
        with self.lock:
            self.auto_active = active
            self.ai_color = int(color)
            self.human_color = -self.ai_color

            if active:
                self.game_state = "AI_THINKING" if self.ai_color == 1 else "WAITING_FOR_HUMAN"
                self.stats['error'] = ""

                if self.game_logic:
                    raw_board = convert_vision_to_board(self.last_data)
                    aligned_board = self.mapper.get_ai_board(raw_board)
                    self.game_logic.board = np.copy(aligned_board)
                    print(f"Auto Mode START. Board Synced.")

                self.prev_board_frame = None
                self.board_stable_start = 0
            else:
                self.game_state = "IDLE"
                self.stats['error'] = ""

    def get_latest_move(self):
        with self.lock: return self.latest_move_data

    # --- ВАЛИДАЦИЯ ---
    def _validate_human_move_against_rules(self, camera_board_aligned):
        if not self.game_logic: return True, None

        legal_moves = self.game_logic.get_valid_moves(self.human_color)
        if not legal_moves: return False, "NO LEGAL MOVES"

        for move in legal_moves:
            temp_game = CheckersGame()
            temp_game.board = np.copy(self.game_logic.board)
            temp_game.make_move(move)

            if np.array_equal(temp_game.board, camera_board_aligned):
                return True, move

        return False, "RULE VIOLATION"

    def _process_auto_logic(self, p_data):
        curr_raw = convert_vision_to_board(p_data)

        is_stable = False
        if self.prev_board_frame is not None and np.array_equal(curr_raw, self.prev_board_frame):
            if self.board_stable_start == 0:
                self.board_stable_start = time.time()
            elif time.time() - self.board_stable_start > 1.5:
                is_stable = True
        else:
            self.board_stable_start = time.time()

        self.prev_board_frame = curr_raw.copy()

        if self.game_state == "WAITING_FOR_HUMAN":
            self.stats['status'] = "WAIT HUMAN..."

            if is_stable and self.game_logic:
                curr_aligned = self.mapper.get_ai_board(curr_raw)

                if np.array_equal(curr_aligned, self.game_logic.board):
                    return

                print("Validating move...")
                is_valid, result = self._validate_human_move_against_rules(curr_aligned)

                if is_valid:
                    print(f"Human move accepted.")
                    self.stats['error'] = ""
                    self.game_logic.make_move(result)
                    self.game_state = "AI_THINKING"
                else:
                    print(f"INVALID MOVE DETECTED: {result}")
                    self.stats['error'] = f"INVALID: {result}"
                    self.stats['status'] = "INVALID MOVE"

        elif self.game_state == "AI_THINKING":
            self.stats['status'] = "AI THINKING..."
            if not self.ai: return

            try:
                best_move = self.ai.get_best_move(self.game_logic.board, self.ai_color)

                if best_move:
                    start, end = best_move[0], best_move[-1]
                    self.game_logic.make_move(best_move)

                    real_start, real_end = self.mapper.invert_move_coords(start, end)

                    # [ИСПРАВЛЕНИЕ] Используем mapper.get_notation для правильных имен
                    str_start = self.mapper.get_notation(real_start[0], real_start[1])
                    str_end = self.mapper.get_notation(real_end[0], real_end[1])
                    notation = f"{str_start} -> {str_end}"

                    self.latest_move_data = {
                        "move_notation": notation,
                        "timestamp": time.time(),
                        "coords": [real_start, real_end]
                    }
                    print(f"AI Move: {notation}")

                    self.game_state = "WAITING_FOR_HUMAN"
                    self.board_stable_start = time.time()
                else:
                    self.stats['status'] = "GAME OVER"
                    self.auto_active = False
            except Exception as e:
                print(f"AI Error: {e}")
                self.auto_active = False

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

                # [ИСПРАВЛЕНИЕ] Используем mapper.get_notation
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
        white = sum(1 for c in data if c['color'] == 'white')
        black = sum(1 for c in data if c['color'] == 'black')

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
            else:
                if self.cap is None or not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(self.cam_id, cv2.CAP_ANY)
                    if self.cap.isOpened():
                        self.cap.set(3, 640);
                        self.cap.set(4, 480);
                        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*'MJPG'))
                    else:
                        time.sleep(1); continue
                ret, frame = self.cap.read()
                if not ret: time.sleep(0.01); continue

            frame_counter += 1
            with self.lock:
                self.raw_frame = frame.copy()
                roi = self.roi_points.copy()

            skip_rate = 2 if self.auto_active else 4
            should_process = (frame_counter % skip_rate == 0)

            if len(roi) == 4 and should_process:
                p_frame, p_data = self.vision.process(frame, roi)
                with self.lock:
                    self.processed_frame = p_frame;
                    self.last_data = p_data
                    self._update_stats(p_data)
                    if self.auto_active: self._process_auto_logic(p_data)
            elif len(roi) != 4:
                with self.lock:
                    self.processed_frame = np.zeros((600, 600, 3), np.uint8)

            elapsed = time.time() - start_time
            wait = (1.0 / self.target_fps) - elapsed
            if wait > 0: time.sleep(wait)