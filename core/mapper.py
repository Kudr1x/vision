import numpy as np


class BoardMapper:
    def __init__(self):
        self.rotation_k = 0

    def set_rotation(self, k):
        """Установка угла поворота (0=0°, 2=180°)"""
        self.rotation_k = k % 4

    def get_ai_board(self, raw_board):
        """Поворачивает матрицу доски для AI"""
        return np.rot90(raw_board, k=self.rotation_k)

    def invert_move_coords(self, start_pos, end_pos):
        """
        Преобразует координаты хода AI (внутренние) обратно в координаты
        картинки (пиксельной сетки) с учетом поворота.
        """
        s_r, s_c = start_pos
        e_r, e_c = end_pos
        for _ in range(self.rotation_k):
            # Формула обратного поворота на 90 градусов
            s_r, s_c = s_c, 8 - 1 - s_r
            e_r, e_c = e_c, 8 - 1 - e_r
        return (s_r, s_c), (e_r, e_c)

    def get_notation(self, r, c):
        """
        [НОВОЕ] Превращает координаты сетки (row, col) в текст (A1, H8)
        с учетом текущего поворота доски.
        r, c - координаты на изображении (0..7)
        """
        if self.rotation_k == 2:  # 180 градусов (Черные внизу)
            # При 180° левый верхний угол (0,0) - это H1
            # Колонка 0 -> H (7), Колонка 7 -> A (0)
            col_char = "ABCDEFGH"[7 - c]
            # Ряд 0 -> 1, Ряд 7 -> 8
            row_char = str(r + 1)
        else:  # 0 градусов (Белые внизу - Стандарт)
            # При 0° левый верхний угол (0,0) - это A8
            col_char = "ABCDEFGH"[c]
            row_char = str(8 - r)

        return f"{col_char}{row_char}"