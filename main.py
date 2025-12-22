import os
import sys

# Добавляем корневую директорию проекта в sys.path для импортов
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.camera import CameraSystem
from web import run_server

if __name__ == "__main__":
    # === ИНИЦИАЛИЗАЦИЯ СИСТЕМЫ ===
    print("=== Checkers Robot System ===")

    # Создаём основной объект системы, который управляет камерой и обработкой видео
    system = CameraSystem()

    try:
        # Запускаем поток обработки видео
        system.start()
        print("System started. Camera stream active.")

        # Запускаем веб-сервер в главном потоке
        # (веб-сервер не блокирует благодаря многопоточности)
        run_server(system, port=8000)

    except KeyboardInterrupt:
        # Корректно завершаем работу при Ctrl+C
        print("\nStopping system...")
    finally:
        # Гарантируем остановку потоков и закрытие ресурсов
        system.stop()
        print("System stopped.")