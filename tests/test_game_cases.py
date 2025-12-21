import numpy as np
import sys
import os
import copy

# Добавляем корень проекта для поиска модулей
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# ИСПРАВЛЕНИЕ: Импорт из checkers_ai
from checkers_ai.game import CheckersGame

BOARD_X = 8
BOARD_Y = 8

class Colors:
    HEADER = '\033[95m'; OKBLUE = '\033[94m'; OKGREEN = '\033[92m'
    WARNING = '\033[93m'; FAIL = '\033[91m'; ENDC = '\033[0m'
    BOLD = '\033[1m'; CYAN = '\033[96m'

def get_board_lines(board):
    symbols = {0: '.', 1: 'w', -1: 'b', 2: 'W', -2: 'B'}
    lines = []
    lines.append("   0 1 2 3 4 5 6 7 ")
    lines.append("  ------------------")
    for r in range(BOARD_Y):
        row_str = f"{r} |"
        for c in range(BOARD_X):
            val = board[r, c]
            sym = symbols.get(val, '?')
            if val > 0: sym = f"{Colors.OKGREEN}{sym}{Colors.ENDC}"
            elif val < 0: sym = f"{Colors.FAIL}{sym}{Colors.ENDC}"
            row_str += f"{sym} "
        row_str += "|"
        lines.append(row_str)
    lines.append("  ------------------")
    return lines

def print_comparison(start_board, target_board, title_start="ДО ХОДА", title_end="ОЖИДАНИЕ"):
    lines_a = get_board_lines(start_board)
    lines_b = get_board_lines(target_board)
    print(f"\n{title_start.center(20)}       {title_end.center(20)}")
    for la, lb in zip(lines_a, lines_b):
        print(f"{la}     {lb}")
    print()

def create_board_from_pieces(pieces):
    board = np.zeros((BOARD_X, BOARD_Y))
    for r, c, val in pieces: board[r, c] = val
    return board

def run_test_case(test_name, start_pieces, target_pieces, player, expect_valid=True):
    print(f"{Colors.HEADER} ТЕСТ: {test_name}{Colors.ENDC}")
    game = CheckersGame()
    start_board = create_board_from_pieces(start_pieces)
    target_board = create_board_from_pieces(target_pieces)
    game.board = np.copy(start_board)

    print_comparison(start_board, target_board, title_start=f"Игрок {player} (Start)", title_end="Цель (Target)")
    valid_moves = game.get_valid_moves(player)
    matched_move = None
    print(f"{Colors.CYAN}Алгоритм нашел {len(valid_moves)} вариантов хода:{Colors.ENDC}")

    for i, move in enumerate(valid_moves):
        temp_game = CheckersGame()
        temp_game.board = np.copy(start_board)
        temp_game.make_move(move)
        path_str = " -> ".join([str(pos) for pos in move])
        if len(move) > 2: path_str += f" ({Colors.BOLD}Взятий: {len(move) - 1}{Colors.ENDC})"
        is_match = np.array_equal(temp_game.board, target_board)
        match_mark = f" {Colors.OKGREEN}[MATCH]{Colors.ENDC}" if is_match else ""
        print(f"  {i + 1}. {path_str}{match_mark}")
        if is_match: matched_move = move

    success = False
    if expect_valid:
        if matched_move:
            print(f"\n{Colors.OKGREEN} УСПЕХ: Ожидаемый ход найден.{Colors.ENDC}")
            success = True
        else:
            print(f"\n{Colors.FAIL} ОШИБКА: Требуемый ход не найден.{Colors.ENDC}")
    else:
        if matched_move:
            print(f"\n{Colors.FAIL} ОШИБКА: Алгоритм разрешил запрещенный ход!{Colors.ENDC}")
        else:
            print(f"\n{Colors.OKGREEN} УСПЕХ: Запрещенный ход корректно отклонен.{Colors.ENDC}")
            success = True
    return success

if __name__ == "__main__":
    print(f"{Colors.BOLD}ЗАПУСК ТЕСТОВ{Colors.ENDC}\n")
    results = []
    # (Все ваши тест-кейсы из файла, добавлены ниже сокращенно для примера)
    # ГРУППА 1: Пешки
    results.append(run_test_case("1. Тихий ход", [(5, 2, 1)], [(4, 3, 1)], 1))
    results.append(run_test_case("2. Выход за границы", [(4, 0, 1)], [(4, 7, 1)], 1, False))
    # ГРУППА 2: Взятия
    results.append(run_test_case("3. Одиночное взятие", [(4, 4, 1), (3, 3, -1)], [(2, 2, 1)], 1))
    results.append(run_test_case("4. Взятие назад", [(3, 3, 1), (4, 4, -1)], [(5, 5, 1)], 1))
    results.append(run_test_case("5. Приоритет взятия", [(4, 4, 1), (3, 3, -1)], [(3, 5, 1), (3, 3, -1)], 1, False))
    results.append(run_test_case("6. Двойное взятие", [(6, 0, 1), (5, 1, -1), (3, 3, -1)], [(2, 4, 1)], 1))
    results.append(run_test_case("7. Тройное взятие", [(7, 0, 1), (6, 1, -1), (4, 3, -1), (2, 5, -1)], [(1, 6, 1)], 1))
    results.append(run_test_case("8. Прерывание серии", [(6, 0, 1), (5, 1, -1), (3, 3, -1)], [(4, 2, 1), (3, 3, -1)], 1, False))
    # ГРУППА 3: Дамки
    results.append(run_test_case("9. Превращение", [(1, 1, 1)], [(0, 0, 2)], 1))
    results.append(run_test_case("10. Дальнобойность", [(7, 0, 2)], [(0, 7, 2)], 1))
    results.append(run_test_case("11. Взятие дамкой", [(7, 0, 2), (4, 3, -1)], [(1, 6, 2)], 1))
    # ГРУППА 4: Сложные
    results.append(run_test_case("12. Зигзаг дамкой", [(7, 0, 2), (5, 2, -1), (3, 2, -1)], [(2, 1, 2)], 1))
    results.append(run_test_case("13. 5 фигур подряд", [(7,0,2),(6,1,-1),(4,1,-1),(2,1,-1),(2,3,-1),(4,5,-1)], [(5,6,2)], 1))
    # ГРУППА 5: Негатив
    results.append(run_test_case("14. Взятие своих", [(4, 4, 1), (3, 3, 1)], [(2, 2, 1), (3, 3, 0)], 1, False))
    results.append(run_test_case("15. Прыжок в воздух", [(4, 4, 1)], [(2, 2, 1)], 1, False))

    print(f"{Colors.HEADER} ТЕСТ: 16. Пат{Colors.ENDC}")
    game_pat = CheckersGame(); game_pat.board = create_board_from_pieces([(1, 0, 1), (0, 1, 1)])
    if len(game_pat.get_valid_moves(1)) == 0:
        print(f"{Colors.OKGREEN} УСПЕХ: Ходов нет.{Colors.ENDC}"); results.append(True)
    else: results.append(False)

    print(f"{Colors.BOLD}ИТОГИ: {sum(results)}/{len(results)} пройдены.{Colors.ENDC}")