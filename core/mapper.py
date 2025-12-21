import numpy as np

class BoardMapper:
    def __init__(self):
        self.rotation_k = 0

    def set_rotation(self, k):
        """Установка угла поворота (0, 1, 2, 3 * 90 градусов)"""
        self.rotation_k = k % 4

    def get_ai_board(self, raw_board):
        """Поворачивает доску так, как ожидает AI"""
        return np.rot90(raw_board, k=self.rotation_k)

    def invert_move_coords(self, start_pos, end_pos):
        """
        Преобразует координаты хода AI обратно в координаты
        реальной картинки с учетом поворота.
        """
        s_r, s_c = start_pos
        e_r, e_c = end_pos
        for _ in range(self.rotation_k):
            # Формула обратного поворота на 90 градусов
            s_r, s_c = s_c, 8 - 1 - s_r
            e_r, e_c = e_c, 8 - 1 - e_r
        return (s_r, s_c), (e_r, e_c)