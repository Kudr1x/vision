import numpy as np
import sys
import os

# Импортируем конфигурацию AI
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from config import AIConfig, GameConfig

# === ГИПЕРПАРАМЕТРЫ СИСТЕМЫ ===
EXPERIMENT_NAME = AIConfig.EXPERIMENT_NAME
LOAD_CHECKPOINT_FILE = AIConfig.LOAD_CHECKPOINT_FILE

# Параметры шашечной доски
BOARD_X = GameConfig.BOARD_SIZE
BOARD_Y = GameConfig.BOARD_SIZE
# ACTION_SIZE = все комбинации (начальная позиция, конечная позиция)
ACTION_SIZE = BOARD_X * BOARD_Y * BOARD_X * BOARD_Y

# Параметры нейросети
EPOCHS = AIConfig.EPOCHS
BATCH_SIZE = AIConfig.BATCH_SIZE
LEARNING_RATE = AIConfig.LEARNING_RATE

# MCTS (Monte Carlo Tree Search) параметры
MCTS_SIMULATIONS = AIConfig.MCTS_SIMULATIONS
CPUCT = AIConfig.MCTS_CPUCT

# Self-play параметры
NUM_ITERATIONS = AIConfig.NUM_ITERATIONS
NUM_GAMES = AIConfig.NUM_GAMES_PER_ITERATION


class CheckersGame:
    # Логика игры в русские шашки: доска, правила, валидация
    
    def __init__(self):
        self.board = np.zeros((BOARD_X, BOARD_Y))
        self.reset_board()

    def reset_board(self):
        # Начальная позиция: чёрные вверху, белые внизу
        # Значения: 1=белая пешка, 2=белая дамка, -1=чёрная пешка, -2=чёрная дамка
        self.board = np.zeros((BOARD_X, BOARD_Y))
        # Чёрные фишки (верхние 3 ряда)
        for r in range(3):
            for c in range(BOARD_X):
                if (r + c) % 2 != 0:  # Только на чёрных клетках
                    self.board[r, c] = -1
        # Белые фишки (нижние 3 ряда)
        for r in range(BOARD_Y - 3, BOARD_Y):
            for c in range(BOARD_X):
                if (r + c) % 2 != 0:
                    self.board[r, c] = 1

    def get_board_state(self):
        # Получить текущее состояние доски
        return self.board

    def is_valid_pos(self, r, c):
        # Проверить, в пределах ли доски координаты
        return 0 <= r < BOARD_Y and 0 <= c < BOARD_X

    def get_valid_moves(self, player):
        # Получить все легальные ходы для игрока
        # Правило: обязательные бьющие ходы имеют приоритет
        capture_moves = self._find_all_capture_moves(player)
        if capture_moves:
            return capture_moves
        simple_moves = self._find_all_simple_moves(player)
        return simple_moves

    def make_move(self, move):
        start_pos = move[0]
        end_pos = move[-1]
        piece = self.board[start_pos]
        self.board[start_pos] = 0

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
                        self.board[scan_r, scan_c] = 0
                        break
                    scan_r += dr
                    scan_c += dc

        self.board[end_pos] = piece

        if piece == 1 and end_pos[0] == 0:
            self.board[end_pos] = 2
        elif piece == -1 and end_pos[0] == BOARD_Y - 1:
            self.board[end_pos] = -2

    def get_canonical_form(self, board, player):
        return board * player

    def _find_all_simple_moves(self, player):
        moves = []
        move_dir = -1 if player == 1 else 1

        for r in range(BOARD_Y):
            for c in range(BOARD_X):
                piece = self.board[r, c]
                if piece == player:
                    for dc in [-1, 1]:
                        nr, nc = r + move_dir, c + dc
                        if self.is_valid_pos(nr, nc) and self.board[nr, nc] == 0:
                            moves.append([(r, c), (nr, nc)])
                elif piece == player * 2:
                    for dr in [-1, 1]:
                        for dc in [-1, 1]:
                            for step in range(1, BOARD_X):
                                nr, nc = r + dr * step, c + dc * step
                                if self.is_valid_pos(nr, nc):
                                    if self.board[nr, nc] == 0:
                                        moves.append([(r, c), (nr, nc)])
                                    else:
                                        break
                                else:
                                    break
        return moves

    def _find_all_capture_moves(self, player):
        all_capture_sequences = []
        for r in range(BOARD_Y):
            for c in range(BOARD_X):
                piece = self.board[r, c]
                if piece == player:
                    sequences = self._find_pawn_captures_recursive(self.board, r, c, player, [(r, c)], [])
                    all_capture_sequences.extend(sequences)
                elif piece == player * 2:
                    sequences = self._find_king_captures_recursive(self.board, r, c, player, [(r, c)], [])
                    all_capture_sequences.extend(sequences)

        if not all_capture_sequences:
            return []

        max_len = max(len(seq) for seq in all_capture_sequences)
        longest_moves = [seq for seq in all_capture_sequences if len(seq) == max_len]
        return longest_moves

    def _find_pawn_captures_recursive(self, board, r, c, player, current_path, captured_in_path, depth=0):
        if depth > 20: return []

        found_sequences = []
        for dr in [-1, 1]:
            for dc in [-1, 1]:
                mid_r, mid_c = r + dr, c + dc
                end_r, end_c = r + 2 * dr, c + 2 * dc

                if self.is_valid_pos(end_r, end_c) and board[end_r, end_c] == 0:
                    enemy_piece = board[mid_r, mid_c]
                    is_opponent = enemy_piece != 0 and np.sign(enemy_piece) != np.sign(player)

                    if is_opponent and (mid_r, mid_c) not in captured_in_path:
                        new_path = current_path + [(end_r, end_c)]
                        new_captured = captured_in_path + [(mid_r, mid_c)]
                        next_board = board.copy()
                        next_board[r, c] = 0
                        next_board[mid_r, mid_c] = 0
                        next_board[end_r, end_c] = player

                        further_sequences = self._find_pawn_captures_recursive(next_board, end_r, end_c, player,
                                                                               new_path, new_captured, depth + 1)
                        if further_sequences:
                            found_sequences.extend(further_sequences)
                        else:
                            found_sequences.append(new_path)
        return found_sequences

    def _find_king_captures_recursive(self, board, r, c, player, current_path, captured_in_path, depth=0):
        if depth > 20: return []
        found_sequences = []

        for dr in [-1, 1]:
            for dc in [-1, 1]:
                enemy_pos = None
                for step in range(1, BOARD_X):
                    scan_r, scan_c = r + dr * step, c + dc * step
                    if not self.is_valid_pos(scan_r, scan_c): break
                    piece_on_path = board[scan_r, scan_c]
                    if piece_on_path != 0 and np.sign(piece_on_path) == np.sign(player): break
                    is_opponent = piece_on_path != 0 and np.sign(piece_on_path) != np.sign(player)
                    if is_opponent and (scan_r, scan_c) not in captured_in_path:
                        enemy_pos = (scan_r, scan_c)
                        break

                if enemy_pos:
                    enemy_r, enemy_c = enemy_pos
                    for step in range(1, BOARD_X):
                        land_r, land_c = enemy_r + dr * step, enemy_c + dc * step
                        if not self.is_valid_pos(land_r, land_c) or board[land_r, land_c] != 0: break
                        if (land_r, land_c) in current_path: continue

                        new_path = current_path + [(land_r, land_c)]
                        new_captured = captured_in_path + [enemy_pos]
                        next_board = board.copy()
                        next_board[r, c] = 0
                        next_board[enemy_pos] = 0
                        next_board[land_r, land_c] = player * 2

                        further_sequences = self._find_king_captures_recursive(next_board, land_r, land_c, player,
                                                                               new_path, new_captured, depth + 1)
                        if further_sequences:
                            found_sequences.extend(further_sequences)
                        else:
                            found_sequences.append(new_path)
        return found_sequences

    def check_game_over(self, player):
        opponent = -player
        opponent_pieces = np.count_nonzero((self.board == opponent) | (self.board == opponent * 2))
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
        valid_moves = self.get_valid_moves_for_board(board, player)
        move_to_execute = None
        for move in valid_moves:
            if self.move_to_action(move) == action:
                move_to_execute = move
                break
        if move_to_execute is None:
            return (board, -player)
        b = np.copy(board)
        temp_game = CheckersGame()
        temp_game.board = b
        temp_game.make_move(move_to_execute)
        return (temp_game.board, -player)

    def get_valid_moves_for_board(self, board, player):
        original_board = self.board
        self.board = board
        moves = self.get_valid_moves(player)
        self.board = original_board
        return moves