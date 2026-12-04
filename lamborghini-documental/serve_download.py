#!/usr/bin/env python3
"""
Lightweight HTTP server (0.0.0.0:8080) with HTTP Range support and
Content-Disposition attachment headers so the user can preview and download
the rendered MP4 directly from Arena's Live Preview.
"""

from __future__ import annotations

import os
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DOC_DIR = Path(__file__).resolve().parent
VIDEO_FILE = DOC_DIR / "lamborghini_historia_9x16.mp4"
FINAL_MIX = DOC_DIR / "assets" / "audio" / "final_mix.mp3"
MUSIC_SCORE = DOC_DIR / "assets" / "audio" / "music_score.mp3"

FILES = {
    "lamborghini_historia_9x16.mp4": (VIDEO_FILE, "video/mp4"),
    "final_mix.mp3": (FINAL_MIX, "audio/mpeg"),
    "music_score.mp3": (MUSIC_SCORE, "audio/mpeg"),
}

HTML_PAGE = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Descargar Video · Historia de Lamborghini (9:16)</title>
  <style>
    :root {
      --bg: #07070a;
      --card: #111218;
      --border: rgba(255, 255, 255, 0.1);
      --amber: #ffb000;
      --amber-hover: #ffc233;
      --text: #ffffff;
      --muted: #a8b0be;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      min-height: 100vh;
      background: radial-gradient(circle at 50% 0%, #1b1508 0%, var(--bg) 55%);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 28px 18px;
    }
    .wrap {
      width: 100%;
      max-width: 820px;
      display: grid;
      grid-template-columns: 300px 1fr;
      gap: 28px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 26px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65);
      align-items: center;
    }
    @media (max-width: 700px) {
      .wrap { grid-template-columns: 1fr; justify-items: center; text-align: center; }
    }
    .player {
      width: 100%;
      max-width: 300px;
      aspect-ratio: 9 / 16;
      background: #000;
      border-radius: 14px;
      overflow: hidden;
      border: 1px solid rgba(255, 255, 255, 0.14);
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.6);
    }
    video {
      width: 100%;
      height: 100%;
      display: block;
      object-fit: contain;
      background: #000;
    }
    .tag {
      display: inline-block;
      color: var(--amber);
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      margin-bottom: 10px;
    }
    h1 {
      font-size: 26px;
      line-height: 1.2;
      font-weight: 800;
      margin-bottom: 10px;
    }
    p.meta {
      color: var(--muted);
      font-size: 14px;
      line-height: 1.55;
      margin-bottom: 22px;
    }
    .btn-primary {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 10px;
      width: 100%;
      padding: 15px 22px;
      background: var(--amber);
      color: #08080a;
      font-weight: 800;
      font-size: 16px;
      text-decoration: none;
      border-radius: 12px;
      transition: background 0.15s ease, transform 0.12s ease;
      margin-bottom: 14px;
    }
    .btn-primary:hover {
      background: var(--amber-hover);
      transform: translateY(-1px);
    }
    .extras {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 8px;
    }
    .btn-sec {
      flex: 1;
      min-width: 160px;
      text-align: center;
      padding: 10px 14px;
      border-radius: 10px;
      border: 1px solid var(--border);
      color: var(--muted);
      font-size: 13px;
      font-weight: 600;
      text-decoration: none;
      background: rgba(255, 255, 255, 0.03);
      transition: color 0.15s ease, border-color 0.15s ease;
    }
    .btn-sec:hover {
      color: var(--text);
      border-color: rgba(255, 176, 0, 0.5);
    }
    .specs {
      margin-top: 20px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
      font-size: 12px;
      color: var(--muted);
    }
    .specs strong {
      display: block;
      color: var(--text);
      font-size: 14px;
      margin-bottom: 2px;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="player">
      <video controls playsinline preload="metadata" src="/stream/lamborghini_historia_9x16.mp4"></video>
    </div>
    <div class="info">
      <span class="tag">Un documental corto · 9:16</span>
      <h1>LA HISTORIA DE LAMBORGHINI</h1>
      <p class="meta">
        Video vertical cinematográfico listo para YouTube Shorts, Instagram Reels y TikTok, con narración en español latinoamericano neutro y música orquestal original.
      </p>
      <a id="dl-btn" class="btn-primary" href="/download/lamborghini_historia_9x16.mp4" download="lamborghini_historia_9x16.mp4">
        ⬇ Descargar Video MP4 (__SIZE_MB__ MB)
      </a>
      <a class="btn-primary" style="background:#24292f;color:#fff;border:1px solid rgba(255,255,255,0.2);" target="_blank" rel="noopener" href="https://github.com/tubevilsan-pixel/open-codesign/raw/arena/786c3611-open-codesign/lamborghini-documental/lamborghini_historia_9x16.mp4?download=1">
        🔗 Enlace Permanente GitHub (MP4 directo)
      </a>
      <script>
        window.addEventListener("load", function () {
          setTimeout(function () {
            var a = document.getElementById("dl-btn");
            if (a) a.click();
          }, 400);
        });
      </script>
      <div class="extras">
        <a class="btn-sec" href="/download/final_mix.mp3" download="lamborghini_mezcla_completa.mp3">
          Descargar Audio Completo (.mp3)
        </a>
        <a class="btn-sec" href="/download/music_score.mp3" download="lamborghini_musica_original.mp3">
          Descargar Música Original (.mp3)
        </a>
      </div>
      <div class="specs">
        <div><strong>1080 × 1920</strong>Vertical 9:16 · 30 fps</div>
        <div><strong>01:00 exacto</strong>H.264 High Profile</div>
        <div><strong>AAC 192 kbps</strong>48 kHz · -13.9 LUFS</div>
      </div>
    </div>
  </div>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        pass

    def do_HEAD(self) -> None:
        self._handle(head_only=True)

    def do_GET(self) -> None:
        self._handle(head_only=False)

    def _handle(self, head_only: bool) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            size_mb = f"{VIDEO_FILE.stat().st_size / (1024 * 1024):.1f}" if VIDEO_FILE.exists() else "26.0"
            body = HTML_PAGE.replace("__SIZE_MB__", size_mb).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
            return

        for prefix, is_download in [("/download/", True), ("/stream/", False)]:
            if path.startswith(prefix):
                fname = path[len(prefix):]
                if fname in FILES and FILES[fname][0].exists():
                    self._serve_file(FILES[fname][0], FILES[fname][1], fname, is_download, head_only)
                    return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def _serve_file(
        self,
        fpath: Path,
        mime: str,
        download_name: str,
        as_attachment: bool,
        head_only: bool,
    ) -> None:
        file_size = fpath.stat().st_size
        range_hdr = self.headers.get("Range")
        start, end = 0, file_size - 1
        status = HTTPStatus.OK

        if range_hdr:
            m = re.match(r"bytes=(\d+)-(\d*)", range_hdr)
            if m:
                start = int(m.group(1))
                if m.group(2):
                    end = min(file_size - 1, int(m.group(2)))
                if start < file_size:
                    status = HTTPStatus.PARTIAL_CONTENT

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Access-Control-Allow-Origin", "*")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        if as_attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()

        if head_only:
            return

        with fpath.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break
                remaining -= len(chunk)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"Download portal listening on http://0.0.0.0:{port}", flush=True)
    server.serve_forever()
