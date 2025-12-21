import http.server
import socketserver
import json
import os
import cv2

# Путь к папке шаблонов относительно этого файла
WEB_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PATH = os.path.join(WEB_DIR, 'templates', 'index.html')


class RequestHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Отключаем мусор в консоли (логов слишком много из-за стрима)
        pass

    @property
    def system(self):
        # Доступ к ядру системы через объект сервера
        return self.server.system

    def do_GET(self):
        try:
            if self.path == '/':
                self.send_response(200)
                self.send_header('Content-type', 'text/html; charset=utf-8')
                self.end_headers()
                if os.path.exists(TEMPLATE_PATH):
                    with open(TEMPLATE_PATH, 'rb') as f:
                        self.wfile.write(f.read())
                else:
                    self.wfile.write(b"Error: Template not found")

            elif self.path == '/get_files':
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                # Получаем список файлов из папки, которую знает система
                files = []
                test_dir = self.system.test_photo_folder
                if os.path.exists(test_dir):
                    files = sorted([f for f in os.listdir(test_dir) if f.lower().endswith(('.png', '.jpg'))])
                self.wfile.write(json.dumps(files).encode('utf-8'))

            elif self.path == '/get_stats':
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                stats = self.system.get_stats()
                self.wfile.write(json.dumps(stats).encode('utf-8'))

            elif self.path == '/get_ai_move':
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
                # Читаем кадр из системы под замком (безопасно)
                with self.system.lock:
                    img = self.system.raw_frame
                # Кодируем в JPEG для браузера
                _, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
                self.send_response(200)
                self.send_header('Content-type', 'image/jpeg')
                self.end_headers()
                self.wfile.write(buf.tobytes())

            elif self.path.startswith('/stream_processed'):
                with self.system.lock:
                    img = self.system.processed_frame
                _, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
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
    """Многопоточный сервер, который не блокирует основной поток"""
    pass


def run_server(system_instance, port=8000):
    """Функция запуска сервера"""
    try:
        # Разрешаем повторное использование порта (чтобы не ждать минуту после перезапуска)
        socketserver.ThreadingTCPServer.allow_reuse_address = True
        server = ThreadedHTTPServer(("", port), RequestHandler)

        # ВНЕДРЕНИЕ ЗАВИСИМОСТИ: Передаем system внутрь сервера
        server.system = system_instance

        print(f"Web Interface: http://localhost:{port}")
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Server Error: {e}")