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

from checkers_ai.game import CheckersGame
from checkers_ai.play import CheckersAI


# ==========================================
# ЧАСТЬ 1: VISION ENGINE
# ==========================================

class CheckersVision:
    def __init__(self, config=None):
        self.mser = cv2.MSER.create(delta=8, min_area=60, max_area=2000)
        self.output_size = (600, 600)

        self.config = {
            'min_radius': 5,
            'max_radius': 40,
            'cluster_distance': 15,
            'center_ring_radius': 3,
            'inner_ring_distance': 9,
            'outer_ring_distance': 22,
            'ring_sample_radius': 2,
            'white_threshold': 20,
            'black_threshold': 20,
            'king_threshold': 30,
            'board_margin': 10,
            'enable_board_check': True,
            'show_grid': True,
            'show_labels': True
        }
        if config:
            self.config.update(config)

    def update_config(self, new_config):
        self.config.update(new_config)

    def process(self, image, corners):
        if image is None or len(corners) != 4:
            return image, []

        try:
            warped = self._warp_perspective(image, corners)
            vis_img = warped.copy()
            gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)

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
                    if cx < margin or cx > 600 - margin or cy < margin or cy > 600 - margin:
                        continue

                color, rank = self._analyze_piece_type(gray, cx, cy)
                grid_pos = self._get_grid_position(cx, cy)

                if self.config['enable_board_check'] and grid_pos == "??":
                    continue

                checkers_data.append({
                    "pos": grid_pos, "coords": [cx, cy], "color": color, "rank": rank
                })

                main_color = (0, 255, 0) if color == "white" else (0, 0, 255)
                thickness = 4 if rank == "king" else 2
                cv2.circle(vis_img, (cx, cy), 18, main_color, thickness)
                if rank == "king":
                    cv2.circle(vis_img, (cx, cy), 24, (0, 215, 255), 2)
                    cv2.putText(vis_img, "K", (cx + 10, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)
                cv2.circle(vis_img, (cx, cy), 2, (0, 255, 255), -1)

                if self.config['show_labels']:
                    cv2.putText(vis_img, grid_pos, (cx - 15, cy - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                    cv2.putText(vis_img, grid_pos, (cx - 15, cy - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            if self.config['show_grid']:
                self._draw_grid_lines(vis_img)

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

        white_th = self.config['white_threshold']
        black_th = self.config['black_threshold']
        king_th = self.config['king_threshold']

        if val_body > val_ring + white_th:
            base_color = "white"
            rank = "king" if val_center > val_ring + king_th else "man"
        elif val_body < val_ring - black_th:
            base_color = "black"
            rank = "king" if val_center < val_ring - king_th else "man"
        else:
            base_color = "white" if val_body > 100 else "black"
            rank = "man"
        return base_color, rank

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
        if 0 <= col < 8 and 0 <= row < 8:
            return f"{'ABCDEFGH'[col]}{8 - row}"
        return "??"

    def _draw_grid_lines(self, img):
        for i in range(1, 8):
            cv2.line(img, (i * 75, 0), (i * 75, 600), (255, 255, 255), 1)
            cv2.line(img, (0, i * 75), (600, i * 75), (255, 255, 255), 1)


# ==========================================
# ЧАСТЬ 2: ИНТЕГРАЦИЯ (AI + CAMERA)
# ==========================================

def convert_vision_to_board(vision_data):
    """
    Переводит данные зрения (список словарей) в numpy-массив 8x8 для game.py
    Белые (White): 1 (пешка), 2 (дамка)
    Черные (Black): -1 (пешка), -2 (дамка)
    """
    board = np.zeros((8, 8))
    for piece in vision_data:
        cx, cy = piece['coords']
        # Предполагаем, что доска 600x600, клетка 75px
        c = int(cx // 75)
        r = int(cy // 75)

        if not (0 <= c < 8 and 0 <= r < 8):
            continue

        val = 1 if piece['color'] == 'white' else -1
        if piece['rank'] == 'king':
            val *= 2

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
        self.static_filename = "test_photo/1.png"
        self.test_photo_folder = "test_photo"

        self.roi_points = []
        self.raw_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.processed_frame = np.zeros((600, 600, 3), dtype=np.uint8)
        self.last_data = []
        self.force_reprocess = False

        self.stats = {
            'white_count': 0,
            'black_count': 0,
            'white_kings': 0,
            'black_kings': 0,
            'total': 0,
            'fps': 0
        }

        self.history = []
        self.max_history = 10

        self.vision = CheckersVision()
        self.last_process_time = time.time()

        # --- ИНИЦИАЛИЗАЦИЯ ИИ ---
        try:
            self.game_logic = CheckersGame()
            model_path = 'checkers_ai/tars/little/model_iter_500.tar'

            if os.path.exists(model_path):
                print(f"Загрузка модели ИИ: {model_path}...")
                self.ai = CheckersAI(model_path, self.game_logic)
                print("AI Engine загружен успешно.")
            else:
                print(f"ВНИМАНИЕ: Файл модели '{model_path}' не найден! ИИ недоступен.")
                self.ai = None
        except Exception as e:
            print(f"Ошибка инициализации ИИ: {e}")
            self.ai = None

    def start(self):
        if self.running: return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        print("Система зрения запущена.")

    def stop(self):
        self.running = False
        if self.thread: self.thread.join()
        if self.cap: self.cap.release()

    def update_config(self, cam_id, fps, filename, mode):
        with self.lock:
            self.target_fps = fps
            self.static_filename = os.path.join(self.test_photo_folder, filename)
            need_restart_cam = (mode == 'stream' and cam_id != self.cam_id)
            self.cam_id = cam_id
            self.use_static_file = (mode == 'static')

            if need_restart_cam and self.cap:
                self.cap.release()
                self.cap = None

    def update_vision_settings(self, settings):
        with self.lock:
            self.vision.update_config(settings)
        print(f"Настройки Vision обновлены: {settings}")

    def get_vision_settings(self):
        with self.lock:
            return self.vision.config.copy()

    def set_roi(self, points):
        with self.lock:
            self.roi_points = points
            print(f"ROI обновлен: {points}")

    def trigger_reprocess(self):
        with self.lock:
            self.force_reprocess = True
        print("Принудительная обработка запущена")

    def get_stats(self):
        with self.lock:
            return self.stats.copy()

    def get_history(self):
        with self.lock:
            return self.history.copy()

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

    def ask_ai_for_move(self, player_color=1):
        """
        Спрашивает у ИИ лучший ход.
        player_color: 1 (белые), -1 (черные)
        """
        if not self.ai:
            return {"error": "Модель ИИ не загружена"}

        with self.lock:
            current_data = self.last_data

        # 1. Конвертируем то, что видит камера, в матрицу
        board_state = convert_vision_to_board(current_data)

        # 2. Спрашиваем ИИ
        try:
            start_time = time.time()
            best_move = self.ai.get_best_move(board_state, player_color)
            calc_time = round(time.time() - start_time, 2)

            if best_move:
                move_str = []
                for r, c in best_move:
                    pos_name = f"{'ABCDEFGH'[c]}{8 - r}"
                    move_str.append(pos_name)

                notation = " -> ".join(move_str)

                return {
                    "status": "success",
                    "move_coords": best_move,
                    "move_notation": notation,
                    "player": "White" if player_color == 1 else "Black",
                    "calc_time": calc_time
                }
            else:
                return {"status": "no_move_found", "message": "Игра окончена или нет ходов"}

        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _update_stats(self, data):
        white = sum(1 for c in data if c['color'] == 'white')
        black = sum(1 for c in data if c['color'] == 'black')
        white_k = sum(1 for c in data if c['color'] == 'white' and c['rank'] == 'king')
        black_k = sum(1 for c in data if c['color'] == 'black' and c['rank'] == 'king')

        self.stats = {
            'white_count': white,
            'black_count': black,
            'white_kings': white_k,
            'black_kings': black_k,
            'total': len(data),
            'fps': round(1.0 / (time.time() - self.last_process_time + 0.001), 1)
        }
        self.last_process_time = time.time()

    def _add_to_history(self, data):
        entry = {
            'timestamp': datetime.now().strftime("%H:%M:%S"),
            'count': len(data),
            'white': sum(1 for c in data if c['color'] == 'white'),
            'black': sum(1 for c in data if c['color'] == 'black')
        }
        self.history.append(entry)
        if len(self.history) > self.max_history:
            self.history.pop(0)

    def _loop(self):
        while self.running:
            start_time = time.time()
            frame = None

            if self.use_static_file:
                if os.path.exists(self.static_filename):
                    frame = cv2.imread(self.static_filename)
                    if frame is None:
                        print(f"Ошибка загрузки файла: {self.static_filename}")
                        frame = np.zeros((600, 800, 3), np.uint8)
                        cv2.putText(frame, "FILE LOAD ERROR", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    frame = np.zeros((600, 800, 3), np.uint8)
                    cv2.putText(frame, f"FILE NOT FOUND: {self.static_filename}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 0, 255), 2)
            else:
                if self.cap is None or not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(self.cam_id, cv2.CAP_V4L2)
                    if self.cap.isOpened():
                        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*'MJPG'))
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    else:
                        time.sleep(1)
                        continue

                ret, frame = self.cap.read()
                if not ret:
                    frame = np.zeros((480, 640, 3), np.uint8)
                    cv2.putText(frame, "CAMERA ERROR", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            with self.lock:
                self.raw_frame = frame.copy()
                current_roi = self.roi_points.copy()
                force_flag = self.force_reprocess
                self.force_reprocess = False

            if len(current_roi) == 4:
                p_frame, p_data = self.vision.process(frame, current_roi)
                with self.lock:
                    self.processed_frame = p_frame
                    self.last_data = p_data
                    self._update_stats(p_data)
                    if len(p_data) > 0:
                        self._add_to_history(p_data)
            else:
                blank = np.zeros((600, 600, 3), np.uint8)
                cv2.putText(blank, "WAITING FOR ROI", (180, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
                with self.lock:
                    self.processed_frame = blank
                    self.last_data = []

            elapsed = time.time() - start_time
            sleep_time = (1.0 / self.target_fps) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


# ==========================================
# ЧАСТЬ 3: ИНТЕРФЕЙС (ОБНОВЛЕННЫЙ)
# ==========================================

system = CameraSystem()
system.start()


def get_image_files():
    folder = 'test_photo'
    if not os.path.exists(folder):
        os.makedirs(folder)
        return []
    exts = ('.png', '.jpg', '.jpeg')
    return sorted([f for f in os.listdir(folder) if f.lower().endswith(exts)])


HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Robot-Shashist v6.0 AI</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        html, body { 
            height: 100vh; overflow: hidden; 
            font-family: 'Segoe UI', sans-serif; background: #1a1a1a; color: #e0e0e0;
        }
        #app-container { display: flex; flex-direction: column; height: 100vh; padding: 10px; gap: 10px; }
        .controls-bar { 
            background: #2d2d2d; padding: 10px 12px; border-radius: 6px; border: 1px solid #555;
            display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 10px; flex-shrink: 0;
        }
        .stats-bar {
            background: #2d2d2d; padding: 10px 15px; border-radius: 6px; border: 1px solid #555;
            display: flex; justify-content: space-around; align-items: center; gap: 15px; flex-shrink: 0;
        }
        .stat-item { display: flex; flex-direction: column; align-items: center; }
        .stat-label { font-size: 10px; color: #b0b0b0; text-transform: uppercase; font-weight: 500; }
        .stat-value { font-size: 20px; font-weight: bold; color: #00ff00; text-shadow: 0 0 10px rgba(0,255,0,0.3); }
        .stat-value.white { color: #4fc3f7; text-shadow: 0 0 10px rgba(79,195,247,0.3); }
        .stat-value.black { color: #ef5350; text-shadow: 0 0 10px rgba(239,83,80,0.3); }
        .panels-container { display: flex; gap: 10px; flex: 1; min-height: 0; }
        .panel { 
            background: #2d2d2d; padding: 10px; border-radius: 6px; border: 1px solid #555;
            flex: 1; display: flex; flex-direction: column; min-width: 0; overflow: hidden;
        }
        .panel h3 { margin: 0 0 8px 0; color: #e0e0e0; border-bottom: 2px solid #4a4a4a; padding-bottom: 8px; font-size: 15px; font-weight: 600; }
        .media-wrapper {
            position: relative; flex: 1; display: flex; align-items: center; justify-content: center;
            min-height: 0; overflow: hidden; background: #1a1a1a; border-radius: 4px;
        }
        canvas, #imgProc { max-width: 100%; max-height: 100%; object-fit: contain; border: 2px solid #666; border-radius: 4px; background: #000; }
        .panel-footer { flex-shrink: 0; padding-top: 8px; }
        pre { 
            text-align: left; font-size: 11px; height: 90px; overflow: auto; 
            background: #1a1a1a; padding: 8px; border-radius: 4px; color: #00ff00; border: 1px solid #555; 
            font-family: 'Consolas', monospace;
        }
        button.ctrl-btn {
            padding: 6px 10px; background: #3a3a3a; color: #e0e0e0; border: 1px solid #666; border-radius: 4px;
            cursor: pointer; font-size: 13px; font-weight: 600; transition: 0.2s;
        }
        button.ctrl-btn:hover { background: #007bff; border-color: #007bff; }
        button.ctrl-btn.success { background: #28a745; border-color: #28a745; }
        button.ctrl-btn.warning { background: #ffc107; color: #000; border-color: #ffc107; }
        button.ctrl-btn.info { background: #17a2b8; border-color: #17a2b8; }
        button.ctrl-btn.purple { background: #6f42c1; border-color: #6f42c1; }
        button.ctrl-btn.ai { background: #e83e8c; border-color: #e83e8c; box-shadow: 0 0 10px rgba(232, 62, 140, 0.4); }
        button.ctrl-btn.ai:hover { background: #d63384; box-shadow: 0 0 15px rgba(232, 62, 140, 0.6); }

        input, select { padding: 6px; background: #3a3a3a; color: white; border: 1px solid #666; border-radius: 4px; }
        input[type=number] { width: 50px; text-align: center; }
        .separator { width: 1px; height: 20px; background: #666; margin: 0 6px; }
        .modal { display: none; position: fixed; z-index: 1000; left: 0; top: 0; width: 100%; height: 100%; background-color: rgba(0,0,0,0.92); }
        .settings-modal-content { background: #2d2d2d; margin: 3% auto; padding: 20px; width: 90%; max-width: 800px; border-radius: 8px; }
    </style>
</head>
<body>
    <div id="app-container">
        <div class="controls-bar">
            <label>Режим:</label>
            <select id="mode" onchange="toggleModeUI(); updateConfig()">
                <option value="static">Фото</option>
                <option value="stream">Камера</option>
            </select>
            <span id="file_input_block">
                <select id="file_select" onchange="updateConfig()"></select>
            </span>
            <span class="separator"></span>
            <input type="number" id="cam_id" value="0">
            <input type="number" id="fps" value="10">
            <button class="ctrl-btn" onclick="updateConfig()">OK</button>
            <span class="separator"></span>
            <button class="ctrl-btn warning" onclick="forceReprocess()">Повтор</button>
            <button class="ctrl-btn success" onclick="saveSnapshot()">Снимок</button>

            <span class="separator"></span>
            <select id="ai_player_color">
                <option value="1">Белые</option>
                <option value="-1">Черные</option>
            </select>
            <button class="ctrl-btn ai" onclick="askAI()">Спросить ИИ</button>
        </div>

        <div class="stats-bar">
            <div class="stat-item"><div class="stat-label">Всего</div><div class="stat-value" id="stat_total">0</div></div>
            <div class="stat-item"><div class="stat-label">Белые</div><div class="stat-value white" id="stat_white">0</div></div>
            <div class="stat-item"><div class="stat-label">Черные</div><div class="stat-value black" id="stat_black">0</div></div>
            <div class="stat-item"><div class="stat-label">FPS</div><div class="stat-value" id="stat_fps">0</div></div>
        </div>

        <div class="panels-container">
            <div class="panel">
                <h3>Входной поток (Кликни 4 угла)</h3>
                <div class="media-wrapper">
                    <canvas id="canvasRaw"></canvas>
                </div>
                <div class="panel-footer">
                    <button class="ctrl-btn" onclick="resetROI()">Сброс ROI</button>
                </div>
            </div>

            <div class="panel">
                <h3>Результат</h3>
                <div class="media-wrapper">
                    <img id="imgProc" />
                </div>
                <div class="panel-footer">
                    <pre id="jsonBox">Ожидание...</pre>
                </div>
            </div>
        </div>
    </div>

    <script>
        const canvas = document.getElementById('canvasRaw');
        const ctx = canvas.getContext('2d');
        const imgProc = document.getElementById('imgProc');
        let roiPoints = [];

        fetch('/get_files').then(r=>r.json()).then(files => {
            const s = document.getElementById('file_select');
            files.forEach(f => { let o = document.createElement('option'); o.value=f; o.innerText=f; s.appendChild(o); });
            toggleModeUI();
            updateConfig();
        });

        function askAI() {
            const color = parseInt(document.getElementById('ai_player_color').value);
            const btn = document.querySelector('button.ai');
            btn.innerText = "Думаю...";
            btn.disabled = true;

            fetch('/ask_ai', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({player: color})
            })
            .then(r => r.json())
            .then(data => {
                btn.innerText = "Спросить ИИ";
                btn.disabled = false;
                if(data.status === 'success') {
                    alert(`ЛУЧШИЙ ХОД (${data.calc_time}с):\n${data.move_notation}`);
                } else {
                    alert(`Ошибка: ${data.message}`);
                }
            });
        }

        function updateConfig() {
            fetch('/config', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    mode: document.getElementById('mode').value,
                    filename: document.getElementById('file_select').value,
                    cam_id: parseInt(document.getElementById('cam_id').value),
                    fps: parseInt(document.getElementById('fps').value)
                })
            });
        }

        function forceReprocess() { fetch('/force_reprocess', { method: 'POST' }); }
        function saveSnapshot() { fetch('/save_snapshot', { method: 'POST' }); }
        function toggleModeUI() {
            document.getElementById('file_input_block').style.display = 
                (document.getElementById('mode').value === 'stream') ? 'none' : 'inline';
        }

        setInterval(() => {
            imgProc.src = '/stream_processed?t=' + Date.now();
            fetch('/get_data').then(r=>r.json()).then(d => {
                document.getElementById('jsonBox').innerText = JSON.stringify(d, null, 2);
            });
            fetch('/get_stats').then(r=>r.json()).then(stats => {
                document.getElementById('stat_total').innerText = stats.total;
                document.getElementById('stat_white').innerText = stats.white_count;
                document.getElementById('stat_black').innerText = stats.black_count;
                document.getElementById('stat_fps').innerText = stats.fps;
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

        function drawROI() {
            if(roiPoints.length > 0) {
                ctx.strokeStyle = '#00ff00'; ctx.lineWidth = 3;
                ctx.beginPath();
                ctx.moveTo(roiPoints[0].x, roiPoints[0].y);
                for(let i=1; i<roiPoints.length; i++) ctx.lineTo(roiPoints[i].x, roiPoints[i].y);
                if(roiPoints.length === 4) ctx.closePath();
                ctx.stroke();
                roiPoints.forEach((p, i) => {
                    ctx.fillStyle = 'red'; ctx.beginPath(); ctx.arc(p.x, p.y, 6, 0, Math.PI*2); ctx.fill();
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
                 fetch('/set_roi', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({points: roiPoints.map(p=>[p.x,p.y])}) });
            }
        });
        function resetROI() { roiPoints = []; fetch('/set_roi', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({points: []}) }); }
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
                self.wfile.write(json.dumps(get_image_files()).encode('utf-8'))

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

            elif self.path == '/get_history':
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                history = system.get_history()
                self.wfile.write(json.dumps(history).encode('utf-8'))

            elif self.path == '/get_vision_settings':
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                settings = system.get_vision_settings()
                self.wfile.write(json.dumps(settings).encode('utf-8'))

            elif self.path.startswith('/stream_raw'):
                with system.lock:
                    img = system.raw_frame
                _, buf = cv2.imencode('.jpg', img)
                self.send_response(200)
                self.send_header('Content-type', 'image/jpeg')
                self.end_headers()
                self.wfile.write(buf.tobytes())

            elif self.path.startswith('/stream_processed'):
                with system.lock:
                    img = system.processed_frame
                _, buf = cv2.imencode('.jpg', img)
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
                system.update_config(data['cam_id'], data['fps'], data['filename'], data['mode'])

            elif self.path == '/set_roi':
                system.set_roi(data['points'])

            elif self.path == '/update_vision_settings':
                system.update_vision_settings(data)

            elif self.path == '/force_reprocess':
                system.trigger_reprocess()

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

            self.send_response(200)
            self.end_headers()
        except Exception as e:
            print(f"POST Error: {e}")
            self.send_error(500, str(e))


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer): pass


print("server started: http://localhost:8000")

try:
    ThreadedHTTPServer(("", 8000), RequestHandler).serve_forever()
except KeyboardInterrupt:
    system.stop()