import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.camera import CameraSystem
from web import run_server

if __name__ == "__main__":
    print("=== Checkers Robot System v7.0 ===")

    system = CameraSystem()

    try:
        system.start()
        print("System started. Camera stream active.")

        run_server(system, port=8000)

    except KeyboardInterrupt:
        print("\nStopping system...")
    finally:
        system.stop()
        print("System stopped.")