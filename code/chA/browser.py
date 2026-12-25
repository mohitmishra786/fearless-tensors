"""Open the page in Chrome, wait for its story, and look for a sentence."""
import functools
import http.server
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
EXPECTED = "Once upon a time, there was a little girl named Lily."
# A second page shows the real one in a frame, and reports what it says.
WATCH = b"""<!doctype html><iframe src="/" width="800" height="600"></iframe>
<script>
setInterval(() => {
  const page = document.querySelector("iframe").contentDocument;
  const texts = ["#story", "#speed"].map((x) => page?.querySelector(x)?.textContent);
  fetch("/said", { method: "POST", body: texts.join("\\n") });
}, 500);
</script>"""
said, done = [""], threading.Event()


class Watch(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/watch":
            return super().do_GET()
        self.answer(WATCH)

    def do_POST(self):
        size = int(self.headers["Content-Length"])
        said[0] = self.rfile.read(size).decode()
        if EXPECTED in said[0]:
            done.set()
        self.answer(b"")

    def answer(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


subprocess.run(["sh", "code/chA/build.sh"], cwd=ROOT, check=True)
chrome = shutil.which("google-chrome") or shutil.which("chromium")
if not chrome:
    sys.exit("no Chrome on this machine")
handler = functools.partial(Watch, directory=str(ROOT / "target/page"))
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
    browser = subprocess.Popen(
        [chrome, "--headless=new", "--no-sandbox", "--disable-gpu", f"--user-data-dir={profile}",
         f"http://127.0.0.1:{server.server_port}/watch"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    found = done.wait(120)
    browser.terminate()
    browser.wait()
if not found:
    sys.exit(f"the story is not there. The page says:\n{said[0]}")
print(f"Chrome shows:\n{said[0]}")
