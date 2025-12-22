import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys
import os

# Импортируем конфигурацию AI
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from config import AIConfig, GameConfig

# === КОНСТАНТЫ ===
BOARD_X = GameConfig.BOARD_SIZE
BOARD_Y = GameConfig.BOARD_SIZE
# Общее количество возможных ходов: любая клетка -> любую другую
ACTION_SIZE = BOARD_X * BOARD_Y * BOARD_X * BOARD_Y

# MCTS параметры
MCTS_SIMULATIONS = AIConfig.MCTS_SIMULATIONS
CPUCT = AIConfig.MCTS_CPUCT


def get_nnet_input_tensor(board, player):
    # Кодируем позицию для нейросети
    # 4 канала: мои пешки, мои дамки, враг пешки, враг дамки
    # Это позволяет нейросети лучше понимать структуру доски
    channels = np.zeros((4, BOARD_Y, BOARD_X))
    channels[0][board == player] = 1         # Канал 0: свои пешки
    channels[1][board == player * 2] = 1     # Канал 1: свои дамки
    channels[2][board == -player] = 1        # Канал 2: пешки противника
    channels[3][board == -player * 2] = 1    # Канал 3: дамки противника
    return torch.FloatTensor(channels).unsqueeze(0)


class ResidualBlock(nn.Module):
    # Остаточный блок - ключевой компонент глубоких нейросетей
    # Skip-соединение позволяет обучать очень глубокие сети
    
    def __init__(self, num_channels):
        super(ResidualBlock, self).__init__()
        # Две сверточные операции с одинаковым количеством каналов
        self.conv1 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_channels)
        self.conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_channels)

    def forward(self, x):
        # Сохраняем оригинальный ввод для skip-соединения
        residual = x
        # Первая сверточно-нормализационно-активационная часть
        out = F.relu(self.bn1(self.conv1(x)))
        # Вторая сверточно-нормализационная часть
        out = self.bn2(self.conv2(out))
        # Добавляем остаток (skip connection) и активируем
        out += residual
        out = F.relu(out)
        return out


class CheckersNet(nn.Module):
    # Основная нейросеть для игры в шашки
    # Использует архитектуру ResNet с двумя головами выхода:
    # 1) Policy head - предсказывает вероятность каждого хода
    # 2) Value head - оценивает позицию (выигрыш/проигрыш/ничья)
    
    def __init__(self):
        super(CheckersNet, self).__init__()
        self.input_channels = 4  # 4-канальный ввод (описано выше)
        self.num_channels = AIConfig.NUM_CHANNELS
        self.num_res_blocks = AIConfig.NUM_RES_BLOCKS

        # ВХОДНОЙ СЛОЙ: преобразуем 4 канала в 128
        self.conv_input = nn.Conv2d(self.input_channels, self.num_channels, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(self.num_channels)

        # ОСНОВНАЯ ЧАСТЬ: башня из остаточных блоков
        self.res_tower = nn.Sequential(
            *[ResidualBlock(self.num_channels) for _ in range(self.num_res_blocks)]
        )

        # === ГОЛОВКА 1: ПОЛИТИКА (какие ходы хорошие) ===
        self.policy_conv = nn.Conv2d(self.num_channels, 32, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * BOARD_X * BOARD_Y, ACTION_SIZE)

        # === ГОЛОВКА 2: ЦЕННОСТЬ (хороша ли позиция) ===
        self.value_conv = nn.Conv2d(self.num_channels, 3, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(3)
        self.value_fc1 = nn.Linear(3 * BOARD_X * BOARD_Y, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.bn_input(self.conv_input(x)))
        x = self.res_tower(x)

        pi = F.relu(self.policy_bn(self.policy_conv(x)))
        pi = pi.view(-1, 32 * BOARD_X * BOARD_Y)
        pi = self.policy_fc(pi)
        pi = F.log_softmax(pi, dim=1)

        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.view(-1, 3 * BOARD_X * BOARD_Y)
        v = F.relu(self.value_fc1(v))
        v = torch.tanh(self.value_fc2(v))

        return pi, v

    def predict(self, board_tensor):
        self.eval()
        with torch.no_grad():
            pi, v = self.forward(board_tensor)
        return torch.exp(pi).data.cpu().numpy()[0], v.data.cpu().numpy()[0][0]

# --- MCTS ---
class MCTS:
    def __init__(self, game, nnet):
        self.game = game
        self.nnet = nnet
        self.Qsa = {}
        self.Nsa = {}
        self.Ns = {}
        self.Ps = {}
        self.device = next(nnet.parameters()).device

    def getActionProb(self, canonicalBoard, turn=0, temp=1):
        for _ in range(MCTS_SIMULATIONS):
            self.search(canonicalBoard, turn=turn)

        s = self.game.get_string_representation(canonicalBoard)
        valid_moves = self.game.get_valid_moves_for_board(canonicalBoard, 1)
        counts = {self.game.move_to_action(m): self.Nsa.get((s, self.game.move_to_action(m)), 0) for m in valid_moves}

        if not counts:
            return np.ones(self.game.getActionSize()) / self.game.getActionSize()

        probs = np.zeros(self.game.getActionSize())

        if temp == 0:
            best_action = max(counts, key=counts.get)
            probs[best_action] = 1
            return probs

        total_visits = sum(counts.values())
        if total_visits == 0:
            return np.ones(self.game.getActionSize()) / self.game.getActionSize()

        for action, count in counts.items():
            probs[action] = count / total_visits

        return probs

    def search(self, canonicalBoard_np, turn=0, depth=0, visited=None):
        if visited is None:
            visited = set()

        s = self.game.get_string_representation(canonicalBoard_np)

        if s in visited:
            return 0

        visited.add(s)

        valid_moves_for_check = self.game.get_valid_moves_for_board(canonicalBoard_np, 1)
        if not valid_moves_for_check:
            return 1

        opponent_pieces = np.count_nonzero((canonicalBoard_np == -1) | (canonicalBoard_np == -2))
        if opponent_pieces == 0:
            return -1

        if s not in self.Ps:
            board_tensor = get_nnet_input_tensor(canonicalBoard_np, 1).to(self.device)
            policy, value = self.nnet.predict(board_tensor)

            if depth == 0 and turn < 10:
                epsilon = 0.25
                legal_actions = [self.game.move_to_action(m) for m in valid_moves_for_check]
                noise = np.random.dirichlet([0.3] * len(legal_actions))
                noise_mask = np.zeros_like(policy)
                for i, action_idx in enumerate(legal_actions):
                    if action_idx < len(noise_mask):
                        noise_mask[action_idx] = noise[i]
                self.Ps[s] = (1 - epsilon) * policy + epsilon * noise_mask
            else:
                self.Ps[s] = policy

            self.Ns[s] = 0
            return -value

        valid_moves = valid_moves_for_check
        if not valid_moves:
            return 0

        best_uct = -float('inf')
        best_act = self.game.move_to_action(valid_moves[0])

        for move in valid_moves:
            a = self.game.move_to_action(move)
            if (s, a) in self.Qsa:
                uct = self.Qsa[(s, a)] + CPUCT * self.Ps[s][a] * math.sqrt(self.Ns[s]) / (1 + self.Nsa[(s, a)])
            else:
                uct = CPUCT * self.Ps[s][a] * math.sqrt(self.Ns[s] + 1e-8)

            if uct > best_uct:
                best_uct = uct
                best_act = a

        a = best_act
        move_to_do = None
        for m in valid_moves:
            if self.game.move_to_action(m) == a:
                move_to_do = m
                break

        next_board_np, next_player = self.game.get_next_state(canonicalBoard_np, 1, move_to_do)
        next_board_np = self.game.get_canonical_form(next_board_np, next_player)

        value = self.search(next_board_np, turn=turn, depth=depth + 1, visited=visited)

        if (s, a) in self.Qsa:
            self.Qsa[(s, a)] = (self.Nsa[(s, a)] * self.Qsa[(s, a)] + value) / (self.Nsa[(s, a)] + 1)
            self.Nsa[(s, a)] += 1
        else:
            self.Qsa[(s, a)] = value
            self.Nsa[(s, a)] = 1

        self.Ns[s] += 1
        return -value


# --- КЛАСС ДЛЯ УПРАВЛЕНИЯ AI ---
class CheckersAI:
    def __init__(self, checkpoint_path, game):
        self.game = game
        self.device = torch.device("cpu")
        self.nnet = CheckersNet().to(self.device)

        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.nnet.load_state_dict(checkpoint['state_dict'])
            self.nnet.eval()
            print("Модель AI успешно загружена.")
        except FileNotFoundError:
            print(f"Ошибка: Файл чекпоинта '{checkpoint_path}' не найден. AI не будет работать.")
            self.nnet = None
        except Exception as e:
            print(f"Произошла ошибка при загрузке модели: {e}")
            self.nnet = None

    def get_best_move(self, board, player):
        if not self.nnet:
            return None

        canonical_board = self.game.get_canonical_form(board, player)
        mcts = MCTS(self.game, self.nnet)
        pi = mcts.getActionProb(canonical_board, temp=0)
        action = np.argmax(pi)

        valid_moves = self.game.get_valid_moves_for_board(board, player)
        for move in valid_moves:
            if self.game.move_to_action(move) == action:
                return move

        return valid_moves[0] if valid_moves else None