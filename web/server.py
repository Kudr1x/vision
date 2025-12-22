import http.server
import socketserver
import json
import os
import cv2
import sys

# Импортируем конфигурацию
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from config import CameraConfig

# Пути к веб-ресурсам
WEB_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PATH = os.path.join(WEB_DIR, 'templates', 'index.html')


class RequestHandler(http.server.BaseHTTPRequestHandler):
    # HTTP обработчик для взаимодействия веб-интерфейса с системой
    
    def log_message(self, format, *args):
        # Отключаем вывод логов (слишком много из-за постоянного видео-потока)
        pass

    @property
    def system(self):
        # Доступ к основной системе через сервер
        return self.server.system

    def do_GET(self):
        # Обработка GET запросов от веб-интерфейса
        try:
            if self.path == '/':
                # Главная страница HTML интерфейса
                self.send_response(200)
                self.send_header('Content-type', 'text/html; charset=utf-8')
                self.end_headers()
                if os.path.exists(TEMPLATE_PATH):
                    with open(TEMPLATE_PATH, 'rb') as f:
                        self.wfile.write(f.read())
                else:
                    self.wfile.write(b"Error: Template not found")

            elif self.path == '/get_files':
                # Список доступных тестовых изображений
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                files = []
                test_dir = self.system.test_photo_folder
                if os.path.exists(test_dir):
                    files = sorted([f for f in os.listdir(test_dir) if f.lower().endswith(('.png', '.jpg'))])
                self.wfile.write(json.dumps(files).encode('utf-8'))

            elif self.path == '/get_stats':
                # Текущая статистика: количество фишек, FPS, состояние
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                stats = self.system.get_stats()
                self.wfile.write(json.dumps(stats).encode('utf-8'))

            elif self.path == '/get_ai_move':
                # Последний рассчитанный ход AI
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                data = self.system.get_latest_move()
                self.wfile.write(json.dumps(data).encode('utf-8'))

            elif self.path == '/get_vision_settings':
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                settings = self.system.get_vision_settings()
                self.wfile.write(json.dumps(settings).encode('utf-8'))

            elif self.path.startswith('/stream_raw'):
                with self.system.lock:
                    img = self.system.raw_frame
                _, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), CameraConfig.JPEG_QUALITY])
                self.send_response(200)
                self.send_header('Content-type', 'image/jpeg')
                self.end_headers()
                self.wfile.write(buf.tobytes())

            elif self.path.startswith('/stream_processed'):
                with self.system.lock:
                    img = self.system.processed_frame
                _, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), CameraConfig.JPEG_QUALITY])
                self.send_response(200)
                self.send_header('Content-type', 'image/jpeg')
                self.end_headers()
                self.wfile.write(buf.tobytes())

            else:
                self.send_error(404)

        except Exception as e:
            print(f"GET Error: {e}")

    def do_POST(self):
        try:
            length = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(length)) if length > 0 else {}

            if self.path == '/config':
                self.system.update_config(
                    data.get('cam_id', 0),
                    data.get('fps', 10),
                    data.get('filename', ''),
                    data.get('mode', 'stream')
                )
            elif self.path == '/set_roi':
                self.system.set_roi(data['points'])
            elif self.path == '/set_rotation':
                self.system.update_rotation(int(data.get('k', 0)))
            elif self.path == '/set_auto':
                self.system.set_auto_mode(data['active'], data['color'])
            elif self.path == '/ask_ai':
                player = int(data.get('player', 1))
                result = self.system.ask_ai_for_move(player)
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(result).encode('utf-8'))
                return
            elif self.path == '/save_snapshot':
                raw, proc = self.system.save_snapshot()
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'raw': raw, 'processed': proc}).encode('utf-8'))
                return
            elif self.path == '/export_data':
                filename = self.system.export_data()
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'filename': filename}).encode('utf-8'))
                return
            elif self.path == '/update_vision_settings':
                self.system.update_vision_settings(data)

            self.send_response(200)
            self.end_headers()
        except Exception as e:
            print(f"POST Error: {e}")
            self.send_error(500, str(e))


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    # Многопоточный HTTP сервер - не блокирует основной поток
    pass


def run_server(system_instance, port=None):
    # Запуск веб-сервера для взаимодействия с интерфейсом
    # Используем конфигурируемый порт (по умолчанию из config)
    if port is None:
        from config import WEB_SERVER_PORT, WEB_SERVER_HOST
        port = WEB_SERVER_PORT
        host = WEB_SERVER_HOST
    else:
        host = ''
    try:
        # Позволяем переиспользовать порт (чтобы не ждать timeout)
        socketserver.ThreadingTCPServer.allow_reuse_address = True
        server = ThreadedHTTPServer((host, port), RequestHandler)

        # Внедряем зависимость: передаём систему в сервер
        server.system = system_instance

        print(f"Web Interface: http://localhost:{port}")
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Server Error: {e}")