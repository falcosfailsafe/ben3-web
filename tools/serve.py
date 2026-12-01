"""Static file server for the demo. Usage: python -I serve.py <root> <port> [--isolate]

--isolate adds COOP/COEP so the page is cross-origin isolated (needed for multi-threaded WASM).
"""
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

root, port, isolate = sys.argv[1], int(sys.argv[2]), "--isolate" in sys.argv


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".wasm": "application/wasm", ".onnx": "application/octet-stream"}

    def end_headers(self):
        if isolate:
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=root)).serve_forever()
