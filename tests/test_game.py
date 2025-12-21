import sys
import os
import numpy as np

# Добавляем корень проекта в sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# ИСПРАВЛЕНИЕ: Импорт из модуля checkers_ai
from checkers_ai.game import CheckersGame


def test_initial_board_and_moves():
    """ Тест: начальная позиция и первые ходы белых. """
    print("--- Запуск теста: Начальная позиция ---")
    game = CheckersGame()

    assert np.count_nonzero(game.board == 1) == 12, "Должно быть 12 белых шашек"
    assert np.count_nonzero(game.board == -1) == 12, "Должно быть 12 черных шашек"

    moves = game.get_valid_moves(1)
    assert len(moves) == 7, "В начальной позиции должно быть 7 ходов для белых"
    print(">>> Тест НАЧАЛЬНОЙ ПОЗИЦИИ пройден!\n")


def test_pawn_capture():
    """ Тест: простое взятие пешкой. """
    print("--- Запуск теста: Взятие пешкой ---")
    game = CheckersGame()
    game.board = np.zeros((8, 8))
    game.board[5, 4] = 1  # Белая
    game.board[4, 3] = -1  # Черная

    moves = game.get_valid_moves(1)
    assert len(moves) == 1, "Должен быть найден 1 ход со взятием"
    assert moves[0] == [(5, 4), (3, 2)], "Неверный путь взятия"
    print(">>> Тест ВЗЯТИЯ ПЕШКОЙ пройден!\n")


def test_king_capture_and_game_over():
    """ Тест: взятие дамкой и проверка завершения игры. """
    print("--- Запуск теста: Взятие дамкой и конец игры ---")
    game = CheckersGame()
    game.board = np.zeros((8, 8))
    game.board[1, 1] = 2  # Белая дамка
    game.board[3, 3] = -1  # Единственная черная пешка

    assert game.check_game_over(1) == 0

    move = game.get_valid_moves(1)[0]
    game.make_move(move)

    assert game.check_game_over(-1) == -1
    print(">>> Тест ВЗЯТИЯ ДАМКОЙ и КОНЦА ИГРЫ пройден!\n")


def test_mini_game_sequence():
    """ Тест: последовательность ходов. """
    print("--- Запуск теста: Мини-игра ---")
    game = CheckersGame()
    game.board = np.zeros((8, 8))
    game.board[5, 2] = 1
    game.board[2, 1] = -1

    print("Начальная расстановка:");
    print(game.board)

    # Ход 1
    game.make_move([(5, 2), (4, 1)])
    assert game.board[5, 2] == 0 and game.board[4, 1] == 1

    # Ход 2
    game.make_move([(2, 1), (3, 2)])
    assert game.board[2, 1] == 0 and game.board[3, 2] == -1

    # Ход 3 (Взятие)
    moves = game.get_valid_moves(1)
    assert len(moves) == 1
    assert moves[0] == [(4, 1), (2, 3)]
    game.make_move(moves[0])

    print("Финальная доска:");
    print(game.board)
    assert game.board[4, 1] == 0 and game.board[3, 2] == 0 and game.board[2, 3] == 1
    print("\n>>> Тест МИНИ-ИГРЫ пройден!\n")


def test_mandatory_capture_with_bystanders():
    """ Тест: Обязательное взятие при наличии простых ходов. """
    print("--- Запуск теста: Обязательное взятие ---")
    game = CheckersGame()
    game.board = np.zeros((8, 8))
    game.board[4, 3] = 1;
    game.board[3, 4] = -1;
    game.board[5, 0] = 1;
    game.board[2, 1] = -1

    moves = game.get_valid_moves(1)
    assert len(moves) == 1, f"Ожидался 1 ход, найдено {len(moves)}"
    expected = [(4, 3), (2, 5)]
    assert moves[0] == expected

    game.make_move(moves[0])
    assert game.board[3, 4] == 0 and game.board[2, 5] == 1
    print("\n>>> Тест ОБЯЗАТЕЛЬНОГО ВЗЯТИЯ пройден!\n")


def test_mid_game_scenario_with_many_pieces():
    """ Тест: Сложная серия взятий. """
    print("--- Запуск теста: Сценарий середины игры ---")
    game = CheckersGame()
    game.board = np.zeros((8, 8))
    # Расстановка
    for r, c in [(7, 0), (6, 1), (5, 2), (7, 4), (6, 5), (5, 6)]: game.board[r, c] = 1
    for r, c in [(0, 1), (1, 2), (2, 3), (0, 5), (1, 6), (2, 7)]: game.board[r, c] = -1

    game.make_move([(5, 2), (4, 3)])  # Белые
    game.make_move([(2, 3), (3, 4)])  # Черные

    moves = game.get_valid_moves(1)
    assert len(moves) == 1
    expected = [(4, 3), (2, 5), (0, 7)]
    assert moves[0] == expected, f"Ожидалось {expected}, получено {moves[0]}"

    game.make_move(moves[0])
    assert game.board[3, 4] == 0 and game.board[1, 6] == 0
    assert game.board[0, 7] == 2  # Дамка
    print("\n>>> Тест СЦЕНАРИЯ СЕРЕДИНЫ ИГРЫ пройден!\n")


if __name__ == '__main__':
    test_initial_board_and_moves()
    test_pawn_capture()
    test_king_capture_and_game_over()
    test_mini_game_sequence()
    test_mandatory_capture_with_bystanders()
    test_mid_game_scenario_with_many_pieces()
    print("====== ВСЕ ТЕСТЫ УСПЕШНО ПРОЙДЕНЫ! ======")