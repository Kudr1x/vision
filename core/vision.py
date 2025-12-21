import cv2
import numpy as np


class CheckersVision:
    def __init__(self, config=None):
        self.mser = cv2.MSER_create(delta=16, min_area=60, max_area=2000)
        self.output_size = (600, 600)
        self.rotation_k = 0  # <--- [НОВОЕ] Храним угол поворота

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

    # <--- [НОВОЕ] Метод для обновления поворота
    def set_rotation(self, k):
        self.rotation_k = k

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

                # Теперь эта функция вернет правильную метку с учетом поворота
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
                    # Чуть подвинем текст, чтобы было красивее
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

    # <--- [НОВОЕ] Обновленная логика координат
    def _get_grid_position(self, x, y):
        col, row = int(x // 75), int(y // 75)

        # Если клик вне доски
        if not (0 <= col < 8 and 0 <= row < 8):
            return "??"

        # Логика поворота меток
        if self.rotation_k == 2:  # 180 градусов (Черные внизу)
            # Инвертируем колонки (0->7 (H), 7->0 (A))
            # Инвертируем ряды (0->1, 7->8)
            # *Примечание: при 0 градусах, row 0 это '8'. При 180, row 0 это '1'.
            char_col = "ABCDEFGH"[7 - col]
            char_row = row + 1
        else:  # 0 градусов (Белые внизу - Стандарт)
            char_col = "ABCDEFGH"[col]
            char_row = 8 - row

        return f"{char_col}{char_row}"

    def _draw_grid_lines(self, img):
        for i in range(1, 8):
            cv2.line(img, (i * 75, 0), (i * 75, 600), (255, 255, 255), 1)
            cv2.line(img, (0, i * 75), (600, i * 75), (255, 255, 255), 1)

        # [НОВОЕ] Отрисовка координат по краям доски
        for i in range(8):
            # Определяем подписи в зависимости от поворота
            if self.rotation_k == 2:
                lbl_x = "ABCDEFGH"[7 - i]
                lbl_y = str(i + 1)
            else:
                lbl_x = "ABCDEFGH"[i]
                lbl_y = str(8 - i)

            # Буквы сверху
            cv2.putText(img, lbl_x, (i * 75 + 30, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            # Цифры слева
            cv2.putText(img, lbl_y, (5, i * 75 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)