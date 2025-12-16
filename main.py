import http.server
import socketserver
import json
import cv2
import numpy as np
import os
import time
import threading
from threading import Lock
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_PHOTO_DIR = os.path.join(BASE_DIR, 'test_photo')
MODEL_PATH = os.path.join(BASE_DIR, 'checkers_ai', 'tars', 'little', 'model_iter_500.tar')

try:
    from checkers_ai.game import CheckersGame
    from checkers_ai.play import CheckersAI
except ImportError:
    print("Module not found. Running in Vision-only mode.")
    CheckersGame = None
    CheckersAI = None


# ==========================================
# ЧАСТЬ 0: MAPPING
# ==========================================
class BoardMapper:
    def __init__(self):
        self.rotation_k = 0

    def set_rotation(self, k):
        self.rotation_k = k % 4

    def get_ai_board(self, raw_board):
        return np.rot90(raw_board, k=self.rotation_k)

    def invert_move_coords(self, start_pos, end_pos):
        s_r, s_c = start_pos
        e_r, e_c = end_pos
        for _ in range(self.rotation_k):
            s_r, s_c = s_c, 8 - 1 - s_r
            e_r, e_c = e_c, 8 - 1 - e_r
        return (s_r, s_c), (e_r, e_c)


# ==========================================
# ЧАСТЬ 1: VISION ENGINE
# ==========================================
class CheckersVision:
    def __init__(self, config=None):
        self.mser = cv2.MSER_create(delta=16, min_area=60, max_area=2000)
        self.output_size = (600, 600)
        self.config = {
            'min_radius': 5, 'max_radius': 40, 'cluster_distance': 15,
            'center_ring_radius': 3, 'inner_ring_distance': 9, 'outer_ring_distance': 22,
            'ring_sample_radius': 2, 'white_threshold': 20, 'black_threshold': 20,
            'king_threshold': 30, 'board_margin': 10, 'enable_board_check': True,
            'show_grid': True, 'show_labels': True
        }
        if config: self.config.update(config)

    def update_config(self, new_config):
        self.config.update(new_config)

    def process(self, image, corners):
        if image is None or len(corners) != 4: return image, []
        try:
            warped = self._warp_perspective(image, corners)
            vis_img = warped.copy()
            gray = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), (3, 3), 0)

            regions, _ = self.mser.detectRegions(gray)
            candidates = []
            for p in regions:
                ((x, y), radius) = cv2.minEnclosingCircle(p)
                if self.config['min_radius'] < radius < self.config['max_radius']:
                    candidates.append(np.array([x, y]))

            detected_checkers = self._cluster_candidates(candidates)
            checkers_data = []

            for checker in detected_checkers:
                cx, cy = int(checker[0]), int(checker[1])
                if self.config['enable_board_check']:
                    margin = self.config['board_margin']
                    if cx < margin or cx > 600 - margin or cy < margin or cy > 600 - margin: continue

                color, rank = self._analyze_piece_type(gray, cx, cy)
                grid_pos = self._get_grid_position(cx, cy)
                if self.config['enable_board_check'] and grid_pos == "??": continue

                checkers_data.append({"pos": grid_pos, "coords": [cx, cy], "color": color, "rank": rank})

                # Отрисовка
                main_color = (0, 255, 0) if color == "white" else (0, 0, 255)
                thickness = 4 if rank == "king" else 2
                cv2.circle(vis_img, (cx, cy), 18, main_color, thickness)

                if rank == "king":
                    cv2.circle(vis_img, (cx, cy), 24, (0, 215, 255), 2)
                    cv2.putText(vis_img, "K", (cx + 10, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)

                cv2.circle(vis_img, (cx, cy), 2, (0, 255, 255), -1)

                if self.config['show_labels']:
                    cv2.putText(vis_img, grid_pos, (cx - 15, cy - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                    cv2.putText(vis_img, grid_pos, (cx - 15, cy - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            if self.config['show_grid']: self._draw_grid_lines(vis_img)
            return vis_img, checkers_data
        except Exception as e:
            print(f"Vision Error: {e}")
            return image, []

    def _analyze_piece_type(self, gray_img, x, y):
        h, w = gray_img.shape

        def get_avg(cx, cy, r):
            roi = gray_img[max(0, cy - r):min(h, cy + r), max(0, cx - r):min(w, cx + r)]
            return np.mean(roi) if roi.size > 0 else 0

        def get_ring_avg(cx, cy, dist):
            r = self.config['ring_sample_radius']
            pts = [(0, dist), (0, -dist), (dist, 0), (-dist, 0)]
            return np.mean([get_avg(cx + dx, cy + dy, r) for dx, dy in pts])

        val_center = get_avg(x, y, self.config['center_ring_radius'])
        val_ring = get_ring_avg(x, y, self.config['inner_ring_distance'])
        val_body = get_ring_avg(x, y, self.config['outer_ring_distance'])

        if val_body > val_ring + self.config['white_threshold']:
            return "white", ("king" if val_center > val_ring + self.config['king_threshold'] else "man")
        elif val_body < val_ring - self.config['black_threshold']:
            return "black", ("king" if val_center < val_ring - self.config['king_threshold'] else "man")
        else:
            return ("white" if val_body > 100 else "black"), "man"

    def _warp_perspective(self, img, corners):
        src = np.float32(corners)
        dst = np.float32([[0, 0], [600, 0], [600, 600], [0, 600]])
        M = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(img, M, (600, 600))

    def _cluster_candidates(self, points):
        if not points: return []
        points = np.array(points)
        dist = self.config['cluster_distance']
        final, used = [], np.zeros(len(points), bool)
        for i in range(len(points)):
            if used[i]: continue
            neighbors = np.where(np.linalg.norm(points - points[i], axis=1) < dist)[0]
            if len(neighbors) >= 1:
                final.append(np.mean(points[neighbors], axis=0))
                used[neighbors] = True
        return final

    def _get_grid_position(self, x, y):
        col, row = int(x // 75), int(y // 75)
        if 0 <= col < 8 and 0 <= row < 8: return f"{'ABCDEFGH'[col]}{8 - row}"
        return "??"

    def _draw_grid_lines(self, img):
        for i in range(1, 8):
            cv2.line(img, (i * 75, 0), (i * 75, 600), (255, 255, 255), 1)
            cv2.line(img, (0, i * 75), (600, i * 75), (255, 255, 255), 1)

    def find_automatic_roi(self, img):
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            edged = cv2.Canny(gray, 50, 150)

            cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

            screenCnt = None
            for c in cnts:
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.02 * peri, True)

                if len(approx) == 4:
                    screenCnt = approx.reshape(4, 2)
                    break

            if screenCnt is not None:
                return self._order_points(screenCnt)
            return []
        except Exception as e:
            print(f"Auto ROI Error: {e}")
            return []

    def _order_points(self, pts):
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]

        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect


# ==========================================
# ЧАСТЬ 2: ИНТЕГРАЦИЯ
# ==========================================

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
        self.target_fps = 1
        self.use_static_file = False
        self.static_filename = "1.png"
        self.test_photo_folder = TEST_PHOTO_DIR

        self.roi_points = []
        self.raw_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.processed_frame = np.zeros((600, 600, 3), dtype=np.uint8)
        self.last_data = []

        self.stats = {'white_count': 0, 'black_count': 0, 'total': 0, 'fps': 0, 'status': 'IDLE'}
        self.last_process_time = time.time()

        self.vision = CheckersVision()
        self.mapper = BoardMapper()

        try:
            if CheckersGame:
                self.game_logic = CheckersGame()
                path = MODEL_PATH
                if not os.path.exists(path): path = 'checkers_ai/tars/little/model_iter_500.tar'
                if os.path.exists(path):
                    self.ai = CheckersAI(path, self.game_logic)
                    print(f"AI Model loaded: {path}")
                else:
                    self.ai = None
            else:
                self.ai = None
        except Exception as e:
            print(f"AI Init Error: {e}")
            self.ai = None

        self.auto_active = False
        self.ai_color = 1
        self.game_state = "IDLE"

        self.board_stable_start = 0
        self.prev_board_frame = None
        self.last_ai_board_state = None

        self.latest_move_data = None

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
            self.target_fps = fps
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
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            raw_path = f"snapshot_raw_{timestamp}.jpg"
            proc_path = f"snapshot_processed_{timestamp}.jpg"
            cv2.imwrite(raw_path, self.raw_frame)
            cv2.imwrite(proc_path, self.processed_frame)
            return raw_path, proc_path

    def export_data(self):
        with self.lock:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"checkers_data_{timestamp}.json"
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
                self.last_ai_board_state = None  # Сброс памяти последнего хода
                print(f"Auto Mode: ON. Color: {self.ai_color}. State: {self.game_state}")
            else:
                self.game_state = "IDLE"
                print("Auto Mode: OFF")

    def get_latest_move(self):
        with self.lock: return self.latest_move_data

    def _process_auto_logic(self, p_data):
        curr_board = convert_vision_to_board(p_data)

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
                        return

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
                    self.board_stable_start = time.time()
                else:
                    self.stats['status'] = "NO MOVES / WIN"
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
        frame_counter = 0  # Счетчик кадров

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
                        # Для Pi лучше ставить небольшое разрешение
                        self.cap.set(3, 640)
                        self.cap.set(4, 480)
                        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*'MJPG'))
                    else:
                        time.sleep(1)
                        continue

                ret, frame = self.cap.read()
                if not ret:
                    # Если кадр не считался, не крашимся, а пробуем снова
                    time.sleep(0.01)
                    continue

            frame_counter += 1  # Увеличиваем счетчик каждый цикл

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
                    # Пропускаем обработку.
                    pass
            else:
                blank = np.zeros((600, 600, 3), np.uint8)
                cv2.putText(blank, "WAITING FOR ROI", (180, 300), 0, 1, (100, 100, 100), 2)
                with self.lock:
                    self.processed_frame = blank

            # Ограничение FPS
            elapsed = time.time() - start_time
            wait = (1.0 / self.target_fps) - elapsed
            if wait > 0: time.sleep(wait)

    def auto_detect_board(self):
        with self.lock:
            frame = self.raw_frame.copy()

        new_roi = self.vision.find_automatic_roi(frame)

        if len(new_roi) == 4:
            # Преобразуем в список словарей для JS [{x:.., y:..}]
            formatted_roi = [{'x': float(p[0]), 'y': float(p[1])} for p in new_roi]
            with self.lock:
                self.roi_points = formatted_roi
            print("Auto ROI: Board found!")
            return True
        else:
            print("Auto ROI: Board NOT found")
            return False


# ==========================================
# ЧАСТЬ 3: ИНТЕРФЕЙС
# ==========================================

system = CameraSystem()
system.start()

HTML_PAGE = """
<!DOCTYPE html>
<html lang="ru">
<head>
    <title>Checkers Vision System</title>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        :root {
            /* Строгая палитра (VS Code style) */
            --bg-root: #1e1e1e;
            --bg-sidebar: #252526;
            --bg-panel: #1e1e1e;
            --bg-input: #3c3c3c;
            --bg-header: #333333;

            --border: #3e3e42;
            --accent: #007acc; /* Строгий синий */
            --accent-hover: #0062a3;
            --success: #388a34; /* Строгий зеленый */
            --warning: #d4bd09; /* Строгий желтый */
            --danger: #ce9178;

            --text-main: #cccccc;
            --text-muted: #858585;

            --font-ui: 'Segoe UI', sans-serif;
            --font-mono: 'Consolas', 'Courier New', monospace;
        }

        * { box-sizing: border-box; outline: none; }    

        body {
            margin: 0; padding: 0;
            font-family: var(--font-ui);
            background-color: var(--bg-root);
            color: var(--text-main);
            height: 100vh;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }

        header {
            background-color: var(--bg-header);
            border-bottom: 1px solid var(--border);
            padding: 0 15px;
            height: 45px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-shrink: 0;
        }

        h1 { font-size: 14px; font-weight: 600; margin: 0; color: #fff; letter-spacing: 0.5px; text-transform: uppercase; }

        .stats-row { display: flex; gap: 20px; font-size: 12px; font-family: var(--font-mono); }
        .stat-item { display: flex; gap: 8px; align-items: center; }
        .stat-label { color: var(--text-muted); }
        .stat-val { color: #fff; font-weight: bold; }
        .stat-val.w { color: #9cdcfe; }
        .stat-val.b { color: #ce9178; }
        .stat-val.status { color: var(--warning); text-transform: uppercase; }

        .workspace {
            display: flex;
            flex: 1;
            overflow: hidden;
        }

        .sidebar {
            width: 260px;
            background: var(--bg-sidebar);
            border-right: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            padding: 10px;
            gap: 15px;
            flex-shrink: 0;
            font-size: 13px;
        }

        .control-group { display: flex; flex-direction: column; gap: 6px; }
        .control-group label { color: var(--text-muted); font-weight: 500; font-size: 11px; text-transform: uppercase; }

        select, input {
            background: var(--bg-input);
            border: 1px solid var(--border);
            color: var(--text-main);
            padding: 6px;
            font-family: var(--font-ui);
            font-size: 12px;
            width: 100%;
        }
        select:focus, input:focus { border-color: var(--accent); }

        button {
            border: 1px solid transparent;
            padding: 8px;
            font-size: 12px;
            cursor: pointer;
            background: var(--bg-input);
            color: var(--text-main);
            transition: background 0.1s;
            text-align: center;
        }
        button:hover { background: #4a4a4a; }

        button.action-primary { background: var(--accent); color: white; }
        button.action-primary:hover { background: var(--accent-hover); }

        button.action-ai { background: #6a1b9a; color: white; margin-top: 5px; }
        button.action-ai:hover { background: #4a148c; }

        button.action-auto { background: #388a34; color: white; font-weight: bold; margin-top: 5px; }
        button.action-auto:hover { background: #2b6a28; }
        button.action-auto.active { background: #d4bd09; color: black; animation: pulse 2s infinite; }

        @keyframes pulse { 0% { opacity: 1; } 50% { opacity: 0.8; } 100% { opacity: 1; } }

        .divider { height: 1px; background: var(--border); margin: 5px 0; }

        .main-view {
            flex: 1;
            display: flex;
            flex-direction: column;
            background: #1e1e1e;
        }

        .screens-container {
            flex: 1;
            display: flex;
            padding: 10px;
            gap: 10px;
            min-height: 0;
        }

        .screen-wrapper {
            flex: 1;
            border: 1px solid var(--border);
            background: #000;
            position: relative;
            display: flex;
            flex-direction: column;
        }

        .screen-label {
            position: absolute;
            top: 0; left: 0;
            background: rgba(0,0,0,0.6);
            color: var(--text-muted);
            font-size: 11px;
            padding: 4px 8px;
            border-bottom-right-radius: 4px;
            z-index: 5;
            pointer-events: none;
        }

        .canvas-box {
            flex: 1;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            width: 100%;
            height: 100%;
        }

        canvas, img { max-width: 100%; max-height: 100%; object-fit: contain; }

        .btn-reset-roi {
            position: absolute;
            top: 5px; right: 5px;
            background: rgba(0,0,0,0.7);
            border: 1px solid var(--border);
            color: #fff;
            padding: 2px 8px;
            font-size: 10px;
            z-index: 10;
        }

        .debug-console {
            height: 180px;
            background: var(--bg-sidebar);
            border-top: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            flex-shrink: 0;
        }

        .console-header {
            padding: 4px 10px;
            background: #2d2d2d;
            border-bottom: 1px solid var(--border);
            font-size: 11px;
            color: var(--text-muted);
            text-transform: uppercase;
            font-weight: 600;
        }

        .console-content {
            flex: 1;
            overflow-y: auto;
            padding: 10px;
            font-family: var(--font-mono);
            font-size: 12px;
            color: #d4d4d4;
            white-space: pre-wrap;
        }

        /* Auto Move Alert */
        .auto-move-box {
            background: #2d2d2d; 
            border: 1px solid #d4bd09; 
            color: #d4bd09; 
            padding: 5px; 
            text-align: center; 
            font-weight: bold; 
            margin-top: 5px; 
            border-radius: 3px;
            display: none;
        }

        ::-webkit-scrollbar { width: 10px; height: 10px; }
        ::-webkit-scrollbar-track { background: var(--bg-root); }
        ::-webkit-scrollbar-thumb { background: #424242; border: 2px solid var(--bg-root); }
        ::-webkit-scrollbar-thumb:hover { background: #4f4f4f; }

    </style>
</head>
<body>

    <header>
        <h1>Robot Vision <span style="color:var(--text-muted); font-weight:400; font-size:11px; margin-left:5px;">System v7.0</span></h1>

        <div class="stats-row">
            <div class="stat-item"><span class="stat-label">MODE:</span><span class="stat-val status" id="stat_status">IDLE</span></div>
            <div class="stat-item"><span class="stat-label">W:</span><span class="stat-val w" id="stat_white">0</span></div>
            <div class="stat-item"><span class="stat-label">B:</span><span class="stat-val b" id="stat_black">0</span></div>
            <div class="stat-item"><span class="stat-label">FPS:</span><span class="stat-val" id="stat_fps" style="color:var(--success)">0</span></div>
        </div>
    </header>

    <div class="workspace">
        <div class="sidebar">
            <div class="control-group">
                <label>Входной сигнал</label>
                <select id="mode" onchange="toggleModeUI(); updateConfig()">
                    <option value="stream">Камера</option>
                    <option value="static">Изображение</option>
                </select>
                <div id="file_input_block" style="display:none;">
                    <select id="file_select" onchange="updateConfig()"></select>
                </div>
                <input type="number" id="cam_id" value="0" placeholder="ID Устройства" onchange="updateConfig()">
            </div>

            <div class="divider"></div>

            <div class="control-group">
                <label>Ориентация доски</label>
                <select id="rotation" onchange="setRotation()">
                    <option value="0">0° (Белые внизу)</option>
                    <option value="2">180° (Черные внизу)</option>
                </select>
            </div>

            <div class="divider"></div>

            <div class="control-group" style="background: #2a2a2a; padding: 5px; border: 1px dashed #444;">
                <label style="color: #d4bd09;">АВТОМАТИЧЕСКАЯ ИГРА</label>
                <select id="auto_color">
                    <option value="1">Робот: БЕЛЫЕ (Ходит первым)</option>
                    <option value="-1">Робот: ЧЕРНЫЕ (Ждет)</option>
                </select>
                <button id="btn_auto" class="action-auto" onclick="toggleAuto()">СТАРТ АВТО</button>
                <div id="last_auto_move" class="auto-move-box"></div>
            </div>

            <div class="divider"></div>

            <div class="control-group">
                <label>Операции</label>
                <button onclick="saveSnapshot()">Сохранить снимок</button>
                <button class="action-primary" onclick="updateConfig()">Применить настройки</button>
            </div>

            <div class="divider"></div>

            <div class="control-group">
                <label>Ручной помощник</label>
                <select id="ai_player_color">
                    <option value="1">Сторона: Белые</option>
                    <option value="-1">Сторона: Черные</option>
                </select>
                <button class="action-ai" onclick="askAI()">Рассчитать (Тест)</button>
            </div>
        </div>

        <div class="main-view">
            <div class="screens-container">
                <div class="screen-wrapper">                    
                    <div class="screen-label">RAW INPUT (Click 4 corners)</div>
                    <button class="btn-reset-roi" style="right: 80px; background: #007acc;" onclick="autoRoi()">АВТО ПОИСК</button>
                    <button class="btn-reset-roi" onclick="resetROI()">Сброс ROI</button>
                    <div class="canvas-box">
                        <canvas id="canvasRaw"></canvas>
                    </div>
                </div>

                <div class="screen-wrapper">
                    <div class="screen-label">PROCESSED / CV</div>
                    <div class="canvas-box">
                        <img id="imgProc" alt="No Signal" />
                    </div>
                </div>
            </div>

            <div class="debug-console">
                <div class="console-header">SYSTEM LOG & DATA</div>
                <div class="console-content" id="jsonBox">System initialized. Waiting for data...</div>
            </div>
        </div>
    </div>

    <script>
        const canvas = document.getElementById('canvasRaw');
        const ctx = canvas.getContext('2d');
        const imgProc = document.getElementById('imgProc');
        let roiPoints = [];

        let isAutoRunning = false;
        let lastAutoMoveTime = 0;
        
        function autoRoi() {
            fetch('/auto_detect_roi', { method: 'POST' })
                .then(r => r.json())
                .then(d => {
                    if(d.status) {
                        console.log(d.message);
                    } else {
                        alert(d.message);
                    }
                });
            

            setTimeout(() => {
                roiPoints = [];
            }, 500);
        }

        fetch('/get_files').then(r=>r.json()).then(files => {
            const s = document.getElementById('file_select');
            s.innerHTML = "";
            files.forEach(f => { 
                let o = document.createElement('option'); 
                o.value=f; 
                o.innerText=f; 
                s.appendChild(o); 
            });
            toggleModeUI();
            updateConfig();
        });

        function toggleAuto() {
            isAutoRunning = !isAutoRunning;
            const btn = document.getElementById('btn_auto');
            const color = document.getElementById('auto_color').value;

            if(isAutoRunning) {
                btn.innerText = "СТОП АВТО";
                btn.classList.add('active');
            } else {
                btn.innerText = "СТАРТ АВТО";
                btn.classList.remove('active');
            }

            fetch('/set_auto', {
                method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ active: isAutoRunning, color: color })
            });
        }

        function askAI() {
            const color = parseInt(document.getElementById('ai_player_color').value);
            const btn = document.querySelector('button.action-ai');
            const originalText = btn.innerText;

            btn.innerText = "Вычисление...";
            btn.disabled = true;

            fetch('/ask_ai', {
                method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({player: color})
            })
            .then(r => r.json())
            .then(data => {
                btn.innerText = originalText;
                btn.disabled = false;
                if(data.status === 'success') {
                    alert(`РЕКОМЕНДАЦИЯ (${data.calc_time}с):\n${data.move_notation}`);
                } else {
                    alert(`ОШИБКА: ${data.message}`);
                }
            })
            .catch(e => {
                btn.innerText = originalText;
                btn.disabled = false;
                alert("Ошибка сети");
            });
        }

        function updateConfig() {
            fetch('/config', {
                method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    mode: document.getElementById('mode').value,
                    filename: document.getElementById('file_select').value,
                    cam_id: parseInt(document.getElementById('cam_id').value) || 0,
                    fps: 10
                })
            });
        }

        function setRotation() {
            const k = parseInt(document.getElementById('rotation').value);
            fetch('/set_rotation', {
                method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({k: k})
            });
        }

        function saveSnapshot() { 
            fetch('/save_snapshot', { method: 'POST' })
                .then(r => r.json())
                .then(d => {
                    const box = document.getElementById('jsonBox');
                    box.innerText = `[INFO] Snapshot saved.\n` + box.innerText;
                });
        }

        function toggleModeUI() {
            const isStream = document.getElementById('mode').value === 'stream';
            document.getElementById('file_input_block').style.display = isStream ? 'none' : 'block';
        }

        setInterval(() => {
            imgProc.src = '/stream_processed?t=' + Date.now();

            // Stats
            fetch('/get_stats').then(r=>r.json()).then(stats => {
                document.getElementById('stat_status').innerText = stats.status || "IDLE";
                document.getElementById('stat_white').innerText = stats.white_count;
                document.getElementById('stat_black').innerText = stats.black_count;
                document.getElementById('stat_fps').innerText = stats.fps;
            });

            fetch('/get_ai_move').then(r=>r.json()).then(d => {
                if(d && d.timestamp > lastAutoMoveTime) {
                    lastAutoMoveTime = d.timestamp;
                    const box = document.getElementById('last_auto_move');
                    box.style.display = 'block';
                    box.innerText = "ХОД: " + d.move_notation;

                    const consoleBox = document.getElementById('jsonBox');
                    const time = new Date().toLocaleTimeString();
                    consoleBox.innerText = `[${time}] AI MOVE: ${d.move_notation}\n` + consoleBox.innerText;
                }
            });

            const tempImg = new Image();
            tempImg.src = '/stream_raw?t=' + Date.now();
            tempImg.onload = () => {
                if(canvas.width !== tempImg.width || canvas.height !== tempImg.height) {
                    canvas.width = tempImg.width;
                    canvas.height = tempImg.height;
                }
                ctx.drawImage(tempImg, 0, 0);
                drawROI();
            }
        }, 150);

        // ROI Drawing
        function drawROI() {
            if(roiPoints.length > 0) {
                ctx.strokeStyle = '#007acc';
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.moveTo(roiPoints[0].x, roiPoints[0].y);
                for(let i=1; i<roiPoints.length; i++) ctx.lineTo(roiPoints[i].x, roiPoints[i].y);
                if(roiPoints.length === 4) ctx.closePath();
                ctx.stroke();

                roiPoints.forEach((p, i) => {
                    ctx.fillStyle = '#ff3333'; 
                    ctx.beginPath(); ctx.arc(p.x, p.y, 4, 0, Math.PI*2); ctx.fill();
                });
            }
        }

        canvas.addEventListener('mousedown', (e) => {
            if(roiPoints.length >= 4) return;
            const rect = canvas.getBoundingClientRect();
            const scaleX = canvas.width / rect.width;
            const scaleY = canvas.height / rect.height;
            roiPoints.push({x: (e.clientX - rect.left) * scaleX, y: (e.clientY - rect.top) * scaleY});
            if(roiPoints.length === 4) {
                 fetch('/set_roi', { 
                     method: 'POST', 
                     headers: {'Content-Type': 'application/json'}, 
                     body: JSON.stringify({points: roiPoints.map(p=>[p.x,p.y])}) 
                 });
            }
        });

        function resetROI() { 
            roiPoints = []; 
            fetch('/set_roi', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({points: []}) }); 
        }
    </script>
</body>
</html>
"""


class RequestHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        try:
            if self.path == '/':
                self.send_response(200)
                self.send_header('Content-type', 'text/html; charset=utf-8')
                self.end_headers()
                self.wfile.write(HTML_PAGE.encode('utf-8'))
            elif self.path == '/get_files':
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                files = []
                if os.path.exists(TEST_PHOTO_DIR):
                    files = sorted([f for f in os.listdir(TEST_PHOTO_DIR) if f.lower().endswith(('.png', '.jpg'))])
                self.wfile.write(json.dumps(files).encode('utf-8'))
            elif self.path == '/get_data':
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                with system.lock:
                    data = system.last_data
                self.wfile.write(json.dumps(data).encode('utf-8'))
            elif self.path == '/get_stats':
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                stats = system.get_stats()
                self.wfile.write(json.dumps(stats).encode('utf-8'))
            elif self.path == '/get_ai_move':
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                data = system.get_latest_move()
                self.wfile.write(json.dumps(data).encode('utf-8'))
            elif self.path == '/get_vision_settings':
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                settings = system.get_vision_settings()
                self.wfile.write(json.dumps(settings).encode('utf-8'))
            elif self.path.startswith('/stream_raw'):
                with system.lock:
                    img = system.raw_frame
                _, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
                self.send_response(200)
                self.send_header('Content-type', 'image/jpeg')
                self.end_headers()
                self.wfile.write(buf.tobytes())

            elif self.path.startswith('/stream_processed'):
                with system.lock:
                    img = system.processed_frame
                _, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
                self.send_response(200)
                self.send_header('Content-type', 'image/jpeg')
                self.end_headers()
                self.wfile.write(buf.tobytes())
        except Exception as e:
            print(f"GET Error: {e}")

    def do_POST(self):
        try:
            length = int(self.headers['Content-Length'])
            data = json.loads(self.rfile.read(length)) if length > 0 else {}

            if self.path == '/config':
                system.update_config(data.get('cam_id', 0), data.get('fps', 10), data.get('filename', ''),
                                     data.get('mode', 'stream'))
            elif self.path == '/set_roi':
                system.set_roi(data['points'])
            elif self.path == '/set_rotation':
                system.update_rotation(int(data.get('k', 0)))
            elif self.path == '/set_auto':
                system.set_auto_mode(data['active'], data['color'])
            elif self.path == '/ask_ai':
                player = int(data.get('player', 1))
                result = system.ask_ai_for_move(player)
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(result).encode('utf-8'))
                return
            elif self.path == '/save_snapshot':
                raw, proc = system.save_snapshot()
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'raw': raw, 'processed': proc}).encode('utf-8'))
                return
            elif self.path == '/export_data':
                filename = system.export_data()
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'filename': filename}).encode('utf-8'))
                return
            elif self.path == '/update_vision_settings':
                system.update_vision_settings(data)
            elif self.path == '/auto_detect_roi':
                success = system.auto_detect_board()
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                msg = "Board found!" if success else "Board not found. Try manually."
                self.wfile.write(json.dumps({'status': success, 'message': msg}).encode('utf-8'))
                return

            self.send_response(200)
            self.end_headers()
        except Exception as e:
            print(f"POST Error: {e}")
            self.send_error(500, str(e))


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer): pass


print(f"server http://localhost:8000 (PID: {os.getpid()})")
try:
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    ThreadedHTTPServer(("", 8000), RequestHandler).serve_forever()
except KeyboardInterrupt:
    system.stop()