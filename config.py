# ============================================================================
# КОНФИГУРАЦИЯ РОБОТА
# ============================================================================


import os

# === ПУТИ К РЕСУРСАМ ===
# Вычисляем пути к ключевым директориям
_CURRENT_FILE = os.path.abspath(__file__)
_PROJECT_ROOT = os.path.dirname(_CURRENT_FILE)

# Директория с тестовыми изображениями
TEST_PHOTO_DIR = os.path.join(_PROJECT_ROOT, 'data', 'test_photos')

# Путь к предобученной AI модели
MODEL_PATH = os.path.join(_PROJECT_ROOT, 'checkers_ai', 'tars', 'little', 'model_iter_500.tar')

# Директория для сохранения снимков экрана
SNAPSHOTS_DIR = os.path.join(_PROJECT_ROOT, 'data', 'snapshots')


# === ПАРАМЕТРЫ ВЕБ-СЕРВЕРА ===
WEB_SERVER_PORT = 8000
WEB_SERVER_HOST = '0.0.0.0'  # Слушать на всех интерфейсах


# === ПАРАМЕТРЫ КАМЕРЫ И ВИДЕО ===
class CameraConfig:
    """Настройки видео-захвата и обработки кадров"""
    
    # ID камеры (0 - первая подключённая камера)
    DEFAULT_CAMERA_ID = 0
    
    # Целевое количество кадров в секунду
    DEFAULT_FPS = 10
    
    # Разрешение видео-захвата
    VIDEO_WIDTH = 640
    VIDEO_HEIGHT = 480
    
    # Кодек видео
    VIDEO_CODEC = 'MJPG'
    
    # Использовать статическое изображение вместо камеры (для тестирования)
    USE_STATIC_FILE = False
    DEFAULT_STATIC_FILENAME = "1.png"
    
    # Качество JPEG при передаче по сети (1-100)
    JPEG_QUALITY = 50


# === ПАРАМЕТРЫ КОМПЬЮТЕРНОГО ЗРЕНИЯ ===
class VisionConfig:
    """Настройки детектора фишек и анализа изображения"""
    
    # Размер выходного изображения (обработанный кадр)
    OUTPUT_SIZE = (400, 400)
    
    # === MSER детектор ===
    # Разница интенсивности для MSER
    MSER_DELTA = 16
    
    # Минимальная площадь региона (пиксели)
    MSER_MIN_AREA = 60
    
    # Максимальная площадь региона (пиксели)
    MSER_MAX_AREA = 2000
    
    # === РАСПОЗНАВАНИЕ ФИШЕК ===
    # Минимальный радиус фишки (пиксели)
    MIN_RADIUS = 5
    
    # Максимальный радиус фишки (пиксели)
    MAX_RADIUS = 40
    
    # Расстояние для кластеризации близких кандидатов (пиксели)
    CLUSTER_DISTANCE = 15
    
    # === ОПРЕДЕЛЕНИЕ ЦВЕТА И ТИПА ===
    # Радиус для сэмплирования центра фишки
    CENTER_RING_RADIUS = 3
    
    # Расстояние для внутреннего кольца (определение базовой позиции)
    INNER_RING_DISTANCE = 9
    
    # Расстояние для внешнего кольца (определение цвета)
    OUTER_RING_DISTANCE = 22
    
    # Радиус для сэмплирования точек на кольцах
    RING_SAMPLE_RADIUS = 2
    
    # Порог для определения белой фишки
    WHITE_THRESHOLD = 20
    
    # Порог для определения чёрной фишки
    BLACK_THRESHOLD = 20
    
    # Порог для определения дамки (король)
    KING_THRESHOLD = 30
    
    # === ВАЛИДАЦИЯ ===
    # Отступ от края доски для проверки валидности (пиксели)
    BOARD_MARGIN = 10
    
    # Проверять ли, находится ли фишка в пределах доски
    ENABLE_BOARD_CHECK = True
    
    # === ВИЗУАЛИЗАЦИЯ ===
    # Показывать ли координатную сетку доски
    SHOW_GRID = True
    
    # Показывать ли шахматные обозначения клеток
    SHOW_LABELS = True
    
    # Цвет для белых фишек (BGR)
    WHITE_COLOR = (0, 255, 0)  # Зелёный
    
    # Цвет для чёрных фишек (BGR)
    BLACK_COLOR = (0, 0, 255)  # Красный
    
    # Цвет для дамок (король)
    KING_COLOR = (0, 215, 255)  # Жёлтый


# === ПАРАМЕТРЫ ЛОГИКИ ИГРЫ ===
class GameConfig:
    """Настройки логики игры в шашки"""
    
    # Размер доски в клетках
    BOARD_SIZE = 8
    
    # Кодирование фишек:
    # 1 = белая пешка
    # 2 = белая дамка (король)
    # -1 = чёрная пешка
    # -2 = чёрная дамка (король)
    
    # Количество строк, где начинают пешки (3 для стандартных шашек)
    INITIAL_PIECE_ROWS = 3
    
    # Допускается ли отступление назад для пешек
    ALLOW_BACKWARD_MOVE = False
    
    # Обязательны ли бьющие ходы (если возможны)
    FORCED_CAPTURE = True


# === ПАРАМЕТРЫ AI И ОБУЧЕНИЯ ===
class AIConfig:
    """Настройки искусственного интеллекта"""
    
    # === MONTE CARLO TREE SEARCH ===
    # Количество симуляций для оценки каждого хода
    MCTS_SIMULATIONS = 150
    
    # Параметр баланса в UCB формуле (исследование vs использование)
    # Выше значение = больше исследования новых веток
    MCTS_CPUCT = 2.1
    
    # === НЕЙРОСЕТЬ ===
    # Количество фильтров в промежуточных слоях
    NUM_CHANNELS = 128
    
    # Количество остаточных блоков (ResNet глубина)
    NUM_RES_BLOCKS = 5
    
    # === ОБУЧЕНИЕ ===
    # Количество эпох обучения за итерацию
    EPOCHS = 6
    
    # Размер батча для обучения
    BATCH_SIZE = 64
    
    # Коэффициент обучения (learning rate)
    LEARNING_RATE = 0.001
    
    # === SELF-PLAY ===
    # Количество итераций self-play обучения
    NUM_ITERATIONS = 600
    
    # Количество игр за итерацию
    NUM_GAMES_PER_ITERATION = 20
    
    # === ЭКСПЕРИМЕНТ ===
    # Имя эксперимента для организации результатов
    EXPERIMENT_NAME = "Exp2"
    
    # Путь к сохранённой модели для загрузки (если None, начинаем заново)
    LOAD_CHECKPOINT_FILE = None


# === ПАРАМЕТРЫ АВТОМАТИЧЕСКОЙ ИГРЫ ===
class AutoGameConfig:
    """Настройки режима автоматической игры"""
    
    # Время стабильности доски для обнаружения хода (секунды)
    BOARD_STABILITY_TIME = 1.5
    
    # Частота обработки кадров в автоматическом режиме
    # (обрабатываем каждый N-й кадр для оптимизации)
    AUTO_MODE_SKIP_RATE = 2
    
    # Частота обработки кадров в режиме ожидания
    MANUAL_MODE_SKIP_RATE = 4
    
    # Начальный цвет AI (1 = белые, -1 = чёрные)
    DEFAULT_AI_COLOR = 1


# === РАЗМЕРЫ И КООРДИНАТЫ ===
class BoardConfig:
    """Параметры доски и координат"""
    
    # Размер каждой клетки доски (пиксели)
    CELL_SIZE = 75
    
    # Полный размер доски после коррекции перспективы
    BOARD_WIDTH = 600
    BOARD_HEIGHT = 600
    
    # Буквы для колонок (шахматная нотация)
    COLUMN_LABELS = "ABCDEFGH"
    
    # Числа для рядов (шахматная нотация)
    # При 0° (белые внизу): ряды нумеруются 8-1 сверху вниз
    # При 180° (чёрные внизу): ряды нумеруются 1-8 сверху вниз
    ROW_LABELS = "87654321"


# === ЛОГИРОВАНИЕ И ОТЛАДКА ===
class DebugConfig:
    """Настройки отладки и логирования"""
    
    # Выводить ли отладочную информацию
    DEBUG_MODE = False
    
    # Выводить ли информацию о ходах AI
    LOG_AI_MOVES = True
    
    # Выводить ли информацию о валидации ходов
    LOG_VALIDATION = True
    
    # Максимальное количество строк в логе консоли (для веб-интерфейса)
    MAX_LOG_LINES = 1000


# === ФУНКЦИЯ ДЛЯ ПОЛУЧЕНИЯ КОНФИГА ===
def get_vision_config_dict():
    """Возвращает полный конфиг компьютерного зрения в виде словаря"""
    return {
        'min_radius': VisionConfig.MIN_RADIUS,
        'max_radius': VisionConfig.MAX_RADIUS,
        'cluster_distance': VisionConfig.CLUSTER_DISTANCE,
        'center_ring_radius': VisionConfig.CENTER_RING_RADIUS,
        'inner_ring_distance': VisionConfig.INNER_RING_DISTANCE,
        'outer_ring_distance': VisionConfig.OUTER_RING_DISTANCE,
        'ring_sample_radius': VisionConfig.RING_SAMPLE_RADIUS,
        'white_threshold': VisionConfig.WHITE_THRESHOLD,
        'black_threshold': VisionConfig.BLACK_THRESHOLD,
        'king_threshold': VisionConfig.KING_THRESHOLD,
        'board_margin': VisionConfig.BOARD_MARGIN,
        'enable_board_check': VisionConfig.ENABLE_BOARD_CHECK,
        'show_grid': VisionConfig.SHOW_GRID,
        'show_labels': VisionConfig.SHOW_LABELS,
    }


# === ЭКСПОРТИРУЕМ ВСЕ КОНФИГИ ===
__all__ = [
    'TEST_PHOTO_DIR',
    'MODEL_PATH',
    'SNAPSHOTS_DIR',
    'WEB_SERVER_PORT',
    'WEB_SERVER_HOST',
    'CameraConfig',
    'VisionConfig',
    'GameConfig',
    'AIConfig',
    'AutoGameConfig',
    'BoardConfig',
    'DebugConfig',
    'get_vision_config_dict',
]
