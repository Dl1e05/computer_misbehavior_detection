"""Живая камера -> MediaMTX под кодом камеры -> фронт (WebRTC) и узел ML (RTSP).

    python scripts/publish_camera.py                                  # камера ноутбука -> cam-laptop
    python scripts/publish_camera.py --list                           # какие камеры видит Windows
    python scripts/publish_camera.py --device "USB Camera" --code cam-usb
    python scripts/publish_camera.py --url http://192.168.1.50:4848/video --code cam-phone   # телефон

Телефон — приложение, которое отдаёт MJPEG или RTSP по Wi-Fi (MagerCam: http://IP:4848/video;
IP Webcam: http://IP:8080/video; любое RTSP: rtsp://...). Телефон и ноутбук — в одной сети.

Потом в интерфейсе (Администрирование -> Камеры) добавить камеру с тем же кодом (cam-laptop):
её увидит оператор, и через poll_s (30 с) её подхватит узел ML со всеми правилами backend_rules.

Нужно: ffmpeg в PATH, MediaMTX на rtsp://127.0.0.1:8554 и в .env корня репозитория — CAMERA_PUBLISH_USER и
CAMERA_PUBLISH_PASSWORD (публикация в MediaMTX стенда — при интеграции ML, README «Что ещё не подключено»). Пока скрипт работает, камера в эфире;
ffmpeg упал или камера пропала — перезапуск через 3 с. Ctrl+C — остановить.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

REPO = Path(__file__).resolve().parents[2]

# Как у демо-камер в mediamtx/mediamtx.yml: H.264 baseline без B-кадров (WebRTC в браузере),
# ключевой кадр раз в секунду (клипы инцидентов режутся по ним), без звука.
ENCODE = ["-an", "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
          "-profile:v", "baseline", "-pix_fmt", "yuv420p", "-bf", "0"]


def read_env(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    return out


def list_devices(ffmpeg: str) -> list[str]:
    """Видеокамеры DirectShow (Windows)."""
    r = subprocess.run([ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return re.findall(r'"([^"]+)" \(video\)', r.stderr)


def input_args(args, devices: list[str]) -> list[str]:
    if args.url:
        a = ["-fflags", "nobuffer"]
        if args.url.startswith("rtsp"):
            a += ["-rtsp_transport", "tcp"]
        elif args.url.startswith("http"):
            a += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "3",
                  # В MJPEG нет меток времени: без часов картинка постепенно отстаёт
                  "-use_wallclock_as_timestamps", "1"]
        return a + ["-i", args.url]
    if sys.platform != "win32":
        return ["-f", "v4l2", "-video_size", args.size, "-i", args.device or "/dev/video0"]
    device = args.device or (devices[0] if devices else None)
    if not device:
        sys.exit("Windows не видит ни одной камеры (--list)")
    return ["-f", "dshow", "-rtbufsize", "100M", "-video_size", args.size, "-i", f"video={device}"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", default=None, help="код камеры = путь в MediaMTX (по умолчанию cam-laptop / cam-phone)")
    p.add_argument("--device", help="имя камеры Windows (--list); по умолчанию первая")
    p.add_argument("--url", help="поток телефона или IP-камеры: http://.../video (MJPEG) или rtsp://...")
    p.add_argument("--size", default="1280x720", help="разрешение камеры ноутбука")
    p.add_argument("--fps", type=int, default=15, help="кадров в секунду в эфир (узел ML берёт process_fps=8)")
    p.add_argument("--rtsp", default=None, help="MediaMTX, по умолчанию rtsp://127.0.0.1:$RTSP_PUBLISH_PORT")
    p.add_argument("--list", action="store_true", help="показать камеры Windows и выйти")
    args = p.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("нет ffmpeg в PATH (winget install Gyan.FFmpeg)")
    devices = list_devices(ffmpeg) if sys.platform == "win32" and not args.url else []
    if args.list:
        print("\n".join(devices) or "камер нет")
        return

    env = {**read_env(REPO / ".env"), **os.environ}
    user, password = env.get("CAMERA_PUBLISH_USER", "camera"), env.get("CAMERA_PUBLISH_PASSWORD", "")
    if not password:
        sys.exit(f"нет CAMERA_PUBLISH_PASSWORD в {REPO / '.env'} (шаблон .env.example)")
    code = args.code or ("cam-phone" if args.url else "cam-laptop")
    base = args.rtsp or f"rtsp://127.0.0.1:{env.get('RTSP_PUBLISH_PORT', '8554')}"
    host = base.split("://", 1)[1].rstrip("/")
    target = f"rtsp://{quote(user, safe='')}:{quote(password, safe='')}@{host}/{code}"

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "warning", *input_args(args, devices),
           "-vf", f"fps={args.fps}", *ENCODE, "-g", str(args.fps),
           "-f", "rtsp", "-rtsp_transport", "tcp", target]
    source = args.url or args.device or (devices[0] if devices else "/dev/video0")
    print(f"{source} -> {base}/{code}\n"
          f"  фронт: добавить камеру с кодом {code} (Администрирование -> Камеры)\n"
          f"  проверить без фронта: ffplay -rtsp_transport tcp {base}/{code}\n"
          "  Ctrl+C — остановить", flush=True)
    while True:
        try:
            code_ = subprocess.call(cmd)
        except KeyboardInterrupt:
            return
        print(f"ffmpeg вышел ({code_}), перезапуск через 3 с", flush=True)
        try:
            time.sleep(3)
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
