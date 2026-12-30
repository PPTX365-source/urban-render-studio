"""离线回归测试：python -m unittest discover -s tests -v"""
import functools
import http.server
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "frames.py"
QUERY = "?signature=exampleSecret%2Fab&v=3"


class VideoHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.requests.append(self.path)
        if self.path != "/clip.mp4" + QUERY:
            self.send_error(403)
            return
        super().do_GET()


class FrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.video = cls.root / "clip.mp4"
        subprocess.run([
            "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=8",
            "-t", "2", "-c:v", "mpeg4", str(cls.video),
        ], check=True)
        handler = functools.partial(VideoHandler, directory=str(cls.root))
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.addClassCleanup(cls.server.server_close)
        cls.server.requests = []
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.server.shutdown)

    def run_frames(self, source, link=""):
        out = self.root / self._testMethodName
        env = dict(os.environ, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1",
                   HOME=str(self.root), XDG_CONFIG_HOME=str(self.root), APPDATA=str(self.root))
        result = subprocess.run([
            sys.executable, "-X", "utf8", str(SCRIPT), "--source", source,
            "--out", str(out), "--timecodes", "00:00,00:01",
        ], input=link + "\n", capture_output=True, encoding="utf-8", env=env, timeout=30)
        for secret in ("exampleSecret", "exampleFragment"):
            self.assertNotIn(secret, result.stdout + result.stderr)
            for path in out.rglob("*"):
                if path.is_file():
                    self.assertNotIn(secret.encode(), path.read_bytes(), path)
        if not result.returncode:
            self.assertEqual(json.loads(result.stdout)["frames"], 2)
            self.assertEqual(len(json.loads((out / "frames.json").read_text(encoding="utf-8"))), 2)
        return result

    def test_local_file(self):
        result = self.run_frames(str(self.video))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_signature_preserved_on_request_only(self):
        link = f"http://127.0.0.1:{self.server.server_port}/clip.mp4{QUERY}#exampleFragment"
        result = self.run_frames("-", link)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("/clip.mp4" + QUERY, self.server.requests)
        self.assertIn("100", result.stderr)

    def test_denied_url_does_not_leak_in_error(self):
        link = f"http://127.0.0.1:{self.server.server_port}/denied.mp4{QUERY}#exampleFragment"
        result = self.run_frames(link)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("/denied.mp4" + QUERY, self.server.requests)
        self.assertIn("访问权限", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
