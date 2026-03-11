import numpy as np
import sys
import os

# Импортируем конфигурацию AI
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from config import AIConfig, GameConfig

# Попытка импортировать Numba для JIT-ускорения
try:
    from numba import jit

    use_numba = FA
except ImportError:
    # Заглушка, если Numba не установлена
    def jit(nopython=True):
        def decorator(func):
            return func

        return decorator


    use_numba = False
    print("WARNING: Numba not installed. AI will be slow. Run 'pip install numba'")

# === ГИПЕРПАРАМЕТРЫ СИСТЕМЫ ===
EXPERIMENT_NAME = AIConfig.EXPERIMENT_NAME
LOAD_CHECKPOINT_FILE = AIConfig.LOAD_CHECKPOINT_FILE

# Параметры шашечной доски
BOARD_X = GameConfig.BOARD_SIZE
BOARD_Y = GameConfig.BOARD_SIZE
ACTION_SIZE = BOARD_X * BOARD_Y * BOARD_X * BOARD_Y

# Параметры нейросети
EPOCHS = AIConfig.EPOCHS
BATCH_SIZE = AIConfig.BATCH_SIZE
LEARNING_RATE = AIConfig.LEARNING_RATE

# MCTS параметры
MCTS_SIMULATIONS = AIConfig.MCTS_SIMULATIONS
CPUCT = AIConfig.MCTS_CPUCT

# Self-play параметры
NUM_ITERATIONS = AIConfig.NUM_ITERATIONS
NUM_GAMES = AIConfig.NUM_GAMES_PER_ITERATION


# === JIT-ОПТИМИЗИРОВАННЫЕ ФУНКЦИИ (CORE LOGIC) ===
# Эти функции работают с чистыми массивами NumPy и компилируются в машинный код

@jit(nopython=True)
def is_valid_pos_fast(r, c):
    return 0 <= r < BOARD_Y and 0 <= c < BOARD_X


@jit(nopython=True)
def find_simple_moves_fast(board, player):
    """
    Быстрый поиск тихих ходов (без взятия).
    Возвращает список массивов: [[r1, c1, r2, c2], ...]
    """
    moves = []
    # Направление движения пешек (белые вверх(-1), черные вниз(+1) в массиве)
    # Предполагаем: 1=White (снизу), -1=Black (сверху) -> White moves index -1, Black +1
    # Но в исходном коде: player 1 moves -1, player -1 moves 1
    move_dir = -1 if player == 1 else 1

    rows, cols = board.shape

    for r in range(rows):
        for c in range(cols):
            piece = board[r, c]

            if piece == 0:
                continue

            # --- Логика для ПЕШЕК ---
            if piece == player:
                for dc in (-1, 1):
                    nr, nc = r + move_dir, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        if board[nr, nc] == 0:
                            # Кодируем ход как 4 числа, чтобы Numba могла типизировать список
                            moves.append((r, c, nr, nc))

            # --- Логика для ДАМОК ---
            elif piece == player * 2:
                for dr in (-1, 1):
                    for dc in (-1, 1):
                        for step in range(1, max(rows, cols)):
                            nr, nc = r + dr * step, c + dc * step
                            if 0 <= nr < rows and 0 <= nc < cols:
                                if board[nr, nc] == 0:
                                    moves.append((r, c, nr, nc))
                                else:
                                    break  # Уперлись в фишку
                            else:
                                break  # Вышли за доску
    return moves


# === КЛАСС ИГРЫ ===

class CheckersGame:
    """
    Логика игры в русские шашки.
    Оптимизированная версия с использованием Numba для генерации ходов.
    """

    def __init__(self):
        self.board = np.zeros((BOARD_X, BOARD_Y), dtype=np.int8)  # Используем int8 для скорости
        self.reset_board()

    def reset_board(self):
        self.board.fill(0)
        # Чёрные фишки (-1)
        for r in range(3):
            for c in range(BOARD_X):
                if (r + c) % 2 != 0:
                    self.board[r, c] = -1
        # Белые фишки (1)
        for r in range(BOARD_Y - 3, BOARD_Y):
            for c in range(BOARD_X):
                if (r + c) % 2 != 0:
                    self.board[r, c] = 1

    def get_board_state(self):
        return self.board

    def is_valid_pos(self, r, c):
        return 0 <= r < BOARD_Y and 0 <= c < BOARD_X

    def get_valid_moves(self, player):
        """
        Получить все легальные ходы.
        Приоритет: взятие обязательно.
        """
        # 1. Сначала ищем взятия (они обязательны)
        capture_moves = self._find_all_capture_moves(player)
        if capture_moves:
            return capture_moves

        # 2. Если взятий нет, ищем тихие ходы (используем JIT)
        # Numba возвращает список кортежей (r1, c1, r2, c2), конвертируем в формат игры
        raw_moves = find_simple_moves_fast(self.board, player)
        simple_moves = []
        for rm in raw_moves:
            simple_moves.append([(rm[0], rm[1]), (rm[2], rm[3])])

        return simple_moves

    def make_move(self, move):
        start_pos = move[0]
        end_pos = move[-1]
        piece = self.board[start_pos]
        self.board[start_pos] = 0

        # Проверка на взятие (если дистанция > 1 клетки или ход состоит из нескольких шагов)
        is_capture = False
        if len(move) > 1:
            if abs(move[0][0] - move[1][0]) > 1:
                is_capture = True

        if is_capture:
            for i in range(len(move) - 1):
                pos1 = move[i]
                pos2 = move[i + 1]
                dr = np.sign(pos2[0] - pos1[0])
                dc = np.sign(pos2[1] - pos1[1])

                scan_r, scan_c = pos1[0] + dr, pos1[1] + dc
                while (scan_r, scan_c) != pos2:
                    if self.board[scan_r, scan_c] != 0:
                        self.board[scan_r, scan_c] = 0  # Удаляем срубленную фишку
                        break
                    scan_r += dr
                    scan_c += dc

        self.board[end_pos] = piece

        # Превращение в дамку
        if piece == 1 and end_pos[0] == 0:
            self.board[end_pos] = 2
        elif piece == -1 and end_pos[0] == BOARD_Y - 1:
            self.board[end_pos] = -2

    def get_canonical_form(self, board, player):
        # Поворачиваем восприятие доски для нейросети, чтобы она всегда играла "за одних"
        return board * player

    def _find_all_capture_moves(self, player):
        # Поиск всех возможных последовательностей взятия
        # (Оставлен на Python, так как рекурсия сложных структур в Numba затруднительна,
        # но оптимизирован за счет уборки лишних проверок)
        all_capture_sequences = []
        rows, cols = self.board.shape

        # Предварительный фильтр: проверяем только клетки с нашими фигурами
        # np.argwhere быстрее циклов Python
        my_pieces = np.argwhere((self.board == player) | (self.board == player * 2))

        for r, c in my_pieces:
            piece = self.board[r, c]
            if piece == player:
                sequences = self._find_pawn_captures_recursive(self.board, r, c, player, [(r, c)], [])
                all_capture_sequences.extend(sequences)
            elif piece == player * 2:
                sequences = self._find_king_captures_recursive(self.board, r, c, player, [(r, c)], [])
                all_capture_sequences.extend(sequences)

        if not all_capture_sequences:
            return []

        # Правило: нужно выбрать самую длинную цепочку взятия
        max_len = max(len(seq) for seq in all_capture_sequences)
        longest_moves = [seq for seq in all_capture_sequences if len(seq) == max_len]
        return longest_moves

    def _find_pawn_captures_recursive(self, board, r, c, player, current_path, captured_in_path, depth=0):
        if depth > 12: return []  # Защита от вечного цикла (маловероятно в шашках, но надежно)

        found_sequences = []
        # Направления для пешки: рубить можно во все 4 стороны
        directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]

        for dr, dc in directions:
            mid_r, mid_c = r + dr, c + dc
            end_r, end_c = r + 2 * dr, c + 2 * dc

            if 0 <= end_r < BOARD_Y and 0 <= end_c < BOARD_X:
                if board[end_r, end_c] == 0:  # Клетка приземления пуста
                    enemy_piece = board[mid_r, mid_c]
                    # Проверяем, что там враг
                    is_opponent = (enemy_piece != 0) and (np.sign(enemy_piece) != np.sign(player))

                    if is_opponent and (mid_r, mid_c) not in captured_in_path:
                        new_path = current_path + [(end_r, end_c)]
                        new_captured = captured_in_path + [(mid_r, mid_c)]

                        # Симулируем взятие на копии
                        next_board = board.copy()
                        next_board[r, c] = 0
                        next_board[mid_r, mid_c] = 0
                        next_board[end_r, end_c] = player

                        further_sequences = self._find_pawn_captures_recursive(
                            next_board, end_r, end_c, player, new_path, new_captured, depth + 1
                        )

                        if further_sequences:
                            found_sequences.extend(further_sequences)
                        else:
                            found_sequences.append(new_path)
        return found_sequences

    def _find_king_captures_recursive(self, board, r, c, player, current_path, captured_in_path, depth=0):
        if depth > 12: return []
        found_sequences = []
        directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]

        for dr, dc in directions:
            enemy_pos = None
            # Дамка летит до препятствия
            for step in range(1, BOARD_X):
                scan_r, scan_c = r + dr * step, c + dc * step
                if not (0 <= scan_r < BOARD_Y and 0 <= scan_c < BOARD_X):
                    break

                piece_on_path = board[scan_r, scan_c]

                if piece_on_path != 0:
                    if np.sign(piece_on_path) == np.sign(player):
                        break  # Своя фишка - путь закрыт
                    else:
                        # Вражеская фишка
                        if (scan_r, scan_c) in captured_in_path:
                            break  # Эту уже рубили
                        enemy_pos = (scan_r, scan_c)
                        break  # Нашли жертву, дальше смотрим место приземления

            if enemy_pos:
                enemy_r, enemy_c = enemy_pos
                # Ищем место приземления ЗА жертвой
                for step in range(1, BOARD_X):
                    land_r, land_c = enemy_r + dr * step, enemy_c + dc * step
                    if not (0 <= land_r < BOARD_Y and 0 <= land_c < BOARD_X):
                        break
                    if board[land_r, land_c] != 0:
                        break  # Место занято

                    if (land_r, land_c) in current_path:
                        continue  # Нельзя возвращаться на свои следы в рамках одного хода (турецкий удар)

                    new_path = current_path + [(land_r, land_c)]
                    new_captured = captured_in_path + [enemy_pos]

                    next_board = board.copy()
                    next_board[r, c] = 0
                    next_board[enemy_pos] = 0
                    next_board[land_r, land_c] = player * 2

                    further_sequences = self._find_king_captures_recursive(
                        next_board, land_r, land_c, player, new_path, new_captured, depth + 1
                    )

                    if further_sequences:
                        found_sequences.extend(further_sequences)
                    else:
                        found_sequences.append(new_path)
        return found_sequences

    def check_game_over(self, player):
        opponent = -player
        # Быстрый подсчет через numpy
        opponent_pieces = np.sum((self.board == opponent) | (self.board == opponent * 2))
        if opponent_pieces == 0: return 1

        possible_moves = self.get_valid_moves(player)
        if not possible_moves: return -1
        return 0

    def getActionSize(self):
        return ACTION_SIZE

    def move_to_action(self, move):
        start_pos, end_pos = move[0], move[-1]
        y1, x1 = start_pos
        y2, x2 = end_pos
        return (y1 * 8 + x1) * 64 + (y2 * 8 + x2)

    def get_string_representation(self, board):
        return board.tobytes()

    def get_next_state(self, board, player, action):
        # Оптимизация: избегаем лишнего вызова get_valid_moves если action уже известен
        # Но для безопасности MCTS сохраняем проверку, но можно оптимизировать
        valid_moves = self.get_valid_moves_for_board(board, player)

        move_to_execute = None
        # Здесь можно ускорить, если action -> move маппинг был бы прямым,
        # но пока оставляем перебор, так как valid_moves обычно мало (<10)
        for move in valid_moves:
            if self.move_to_action(move) == action:
                move_to_execute = move
                break

        if move_to_execute is None:
            return (board, -player)

        b = np.copy(board)
        # Применяем ход напрямую на доске (inline), без создания объекта Game
        # Это значительно ускоряет симуляцию
        self._apply_move_to_board(b, move_to_execute)

        return (b, -player)

    def _apply_move_to_board(self, board, move):
        """Вспомогательный метод для применения хода к 'сырой' доске numpy"""
        start_pos = move[0]
        end_pos = move[-1]
        piece = board[start_pos]
        board[start_pos] = 0

        if len(move) > 1 and abs(move[0][0] - move[1][0]) > 1:
            for i in range(len(move) - 1):
                pos1 = move[i]
                pos2 = move[i + 1]
                dr = np.sign(pos2[0] - pos1[0])
                dc = np.sign(pos2[1] - pos1[1])
                scan_r, scan_c = pos1[0] + dr, pos1[1] + dc
                while (scan_r, scan_c) != pos2:
                    if board[scan_r, scan_c] != 0:
                        board[scan_r, scan_c] = 0
                        break
                    scan_r += dr
                    scan_c += dc

        board[end_pos] = piece
        if piece == 1 and end_pos[0] == 0:
            board[end_pos] = 2
        elif piece == -1 and end_pos[0] == BOARD_Y - 1:
            board[end_pos] = -2

    def get_valid_moves_for_board(self, board, player):
        # Сохраняем текущее состояние
        original_board = self.board
        # Устанавливаем анализируемое состояние
        self.board = board
        # Получаем ходы
        moves = self.get_valid_moves(player)
        # Восстанавливаем состояние
        self.board = original_board
        return moves