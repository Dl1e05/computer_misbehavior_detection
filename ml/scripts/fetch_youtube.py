"""Кражи и вандализм с YouTube: поиск -> листы кадров -> куски с камеры -> dev/test. Правила — reports/eval/THEFT_YT.md.

    python scripts/fetch_youtube.py search                    # запросы -> data/annotations/yt_candidates.csv
    python scripts/fetch_youtube.py sheets --ids A,B,C        # листы кадров из превью YouTube (сами ролики не качаются)
    python scripts/fetch_youtube.py cut                       # куски из yt_segments.csv -> data/raw/youtube/ (<= 720p)
    python scripts/fetch_youtube.py review --ids A,B          # подробные листы скачанных кусков (секунды исходного ролика)
    python scripts/fetch_youtube.py sources                   # список роликов с авторами и ссылками -> docs/SOURCES.txt
    python scripts/fetch_youtube.py split                     # новым случаям — dev/test (по случаю; старые не меняются)

Нужны yt-dlp[default], Node.js и ffmpeg. Только исследование: видео не публикуем, лица не распознаём, в git — ссылки и время.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "data" / "annotations" / "yt_candidates.csv"
SEGS = ROOT / "data" / "annotations" / "yt_segments.csv"
OUT = ROOT / "data" / "raw" / "youtube"
SHEETS = ROOT / "data" / "processed" / "youtube" / "sheets"
CAND_FIELDS = ["video_id", "kind", "duration_s", "channel", "title", "query"]
SEG_FIELDS = ["clip_id", "video_id", "incident", "type", "place", "object", "cam_start_s", "cam_end_s", "act_start_s",
              "act_end_s", "quality", "split", "note"]
SOURCES, MARK = ROOT / "docs" / "SOURCES.txt", "ЧАСТЬ 2. РОЛИКИ С YOUTUBE"
MAX_DUR, PAD_S = 600, 10.0

QUERIES = {
    "theft": [
        "laptop stolen library cctv", "laptop theft office cctv footage", "laptop stolen cafe caught on camera",
        "laptop stolen coffee shop surveillance video", "student laptop stolen university surveillance video",
        "thief steals laptop from classroom cctv", "thief steals phone from desk cctv", "phone stolen from table cctv restaurant",
        "mobile theft in office cctv", "mobile theft college cctv", "mobile theft hostel cctv footage",
        "mobile phone stolen waiting room hospital cctv", "bag stolen restaurant chair cctv", "handbag stolen cafe cctv footage",
        "backpack stolen cctv indoor", "backpack stolen library caught on camera", "bag theft office cctv footage",
        "purse stolen church caught on camera", "wallet stolen office surveillance video", "gym locker room bag theft cctv",
        "hotel lobby bag theft cctv", "thief steals projector school cctv", "computer stolen from school surveillance video",
        "monitor stolen office cctv", "coaching class mobile theft cctv",
        "кража ноутбука из офиса камера наблюдения", "кража телефона со стола видео камера", "кража сумки в кафе видео с камеры",
        "кража рюкзака камера видеонаблюдения", "кража в университете видео камера", "кража в школе телефон камера",
        "кража в библиотеке видео", "кража в общежитии камера", "украл телефон в аудитории видео",
        "ұялы телефон ұрлады камера", "robo de laptop cafetería cámara", "robo de mochila restaurante cámara seguridad",
        "robo celular oficina cámara de seguridad", "furto notebook faculdade câmera", "furto celular escritório câmera segurança",
        "laptop çalındı güvenlik kamerası", "kafede çanta hırsızlığı güvenlik kamerası"],
    "vandalism": [
        "vandalism school hallway surveillance video", "school vandalism caught on camera classroom", "vandal smashes computers cctv",
        "man smashes monitor office cctv", "man smashes computer office caught on camera", "angry customer destroys office cctv",
        "man destroys hospital reception cctv", "man kicks glass door cctv indoor", "kicks door lobby surveillance video",
        "breaks glass door inside building cctv", "elevator vandalism cctv", "lift vandalism cctv kicking door",
        "vandal spray paint hallway surveillance video", "graffiti indoor caught on cctv", "man throws chair office cctv",
        "man smashes tv lobby cctv", "university vandalism surveillance video", "dormitory vandalism surveillance video",
        "vending machine smashed cctv indoor", "atm smashed cctv indoor",
        "вандализм в подъезде камера", "вандал в лифте камера видеонаблюдения", "разбил монитор в офисе камера",
        "погром в офисе камера видеонаблюдения", "разгромил регистратуру камера", "вандализм в школе камера",
        "сломал дверь камера видеонаблюдения подъезд", "разбил терминал камера видеонаблюдения",
        "vandalismo elevador câmera segurança", "vandalismo escuela cámara de seguridad",
                  "сломал камеру в лифте видео", "разбил камеру в подъезде попал на видео", "вандал закрасил камеру в подъезде",
                  "вандал разрисовал подъезд камера", "выбил дверь в подъезде камера видеонаблюдения", "вандалы в подъезде сломали видео с камеры",
                  "хулиганы громят подъезд видеонаблюдение", "разбил стекло в подъезде камера видеонаблюдения",
                  "вандал сломал лифт камера видеонаблюдения", "подростки сломали дверь школы камера видеонаблюдения",
                  "man breaks security camera in hallway", "vandal smashes security camera apartment building",
                  "destroys security camera elevator cctv", "vandal breaks elevator caught on cctv", "kids vandalize apartment hallway camera",
                  "man kicks glass door lobby cctv", "spray paints security camera indoor", "rompe cámara de seguridad edificio",
                  "vándalo destruye ascensor cámara", "quebrou câmera de segurança prédio", "homem quebra porta de vidro câmera de segurança prédio",
                  "apartman güvenlik kamerası kırdı", "asansöre zarar verdi güvenlik kamerası"],
}
STOP = ("prank", "movie clip", "movieclips", "the office us", "gameplay", "#minecraft", "gta ", "roblox", "asmr", "how to ",
        "tutorial", "social experiment", "пранк", "социальный эксперимент", "trailer", "full episode", "car window", "porch pirate",
        "package theft", "bank robbery", "jewel", "bike theft", "motorcycle", "catalytic")


def ydl(**kw):
    import yt_dlp
    return yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "js_runtimes": {"node": {}}, "ignoreerrors": True, **kw})


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fields)
        w.writeheader()
        w.writerows(rows)


# ---------- поиск ----------

def search(args) -> None:
    rows = {r["video_id"]: r for r in read(CAND)}
    with ydl(extract_flat=True) as y:
        for kind, queries in QUERIES.items():
            for q in queries:
                res = y.extract_info(f"ytsearch{args.n}:{q}", download=False) or {}
                new = 0
                for e in res.get("entries") or []:
                    title, dur = (e.get("title") or "").strip(), e.get("duration") or 0
                    if e["id"] in rows or not 5 <= dur <= MAX_DUR or any(s in title.lower() for s in STOP):
                        continue
                    rows[e["id"]] = {"video_id": e["id"], "kind": kind, "duration_s": int(dur),
                                     "channel": e.get("channel") or "", "title": " ".join(title.split()), "query": q}
                    new += 1
                print(f"{kind}: {q}: новых {new}", flush=True)
                time.sleep(args.sleep)
    write(CAND, CAND_FIELDS, list(rows.values()))
    print(f"кандидатов {len(rows)} -> {CAND.relative_to(ROOT)}")


# ---------- листы кадров ----------

def storyboard(info: dict) -> list[tuple[float, object]]:
    """Кадры-превью самого крупного размера: [(секунда, картинка)]."""
    from PIL import Image
    sb = [f for f in info.get("formats") or [] if str(f.get("format_id", "")).startswith("sb") and f.get("fragments")]
    if not sb:
        return []
    f = max(sb, key=lambda z: (z.get("width") or 0))
    w, h, step, out = f["width"], f["height"], 1.0 / f["fps"], []
    for frag in f["fragments"]:
        im = Image.open(io.BytesIO(urllib.request.urlopen(frag["url"], timeout=30).read())).convert("RGB")
        for y in range(0, im.height - h + 1, h):
            for x in range(0, im.width - w + 1, w):
                t = len(out) * step
                if t > (info.get("duration") or 0):
                    return out
                out.append((t, im.crop((x, y, x + w, y + h))))
    return out


def sheets(args) -> None:
    """Страницы по --per роликов: на ролик — полоса до --frames кадров с секундами."""
    from PIL import Image, ImageDraw
    SHEETS.mkdir(parents=True, exist_ok=True)
    ids = [i for i in args.ids.split(",") if i]
    cols, tw, th, strips = 8, 200, 112, []
    with ydl(skip_download=True) as y:
        for vid in ids:
            info = y.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
            fr = storyboard(info) if info else []
            if not fr:
                print(f"{vid}: нет превью", flush=True)
                continue
            fr = [f for f in fr if args.start <= f[0] <= args.end]
            if len(fr) > args.frames:
                fr = [fr[round(i * (len(fr) - 1) / (args.frames - 1))] for i in range(args.frames)]
            rows = -(-len(fr) // cols)
            im = Image.new("RGB", (cols * tw, 16 + rows * th), "black")
            d = ImageDraw.Draw(im)
            d.text((3, 2), f"{vid}  {info.get('duration')} s", fill="yellow")
            for i, (t, f) in enumerate(fr):
                x, yy = i % cols * tw, 16 + i // cols * th
                im.paste(f.resize((tw, th)), (x, yy))
                d.rectangle((x, yy, x + 34, yy + 11), fill="black")
                d.text((x + 2, yy), f"{t:.0f}", fill="lime")
            strips.append(im)
            time.sleep(args.sleep)
    for n in range(0, len(strips), args.per):
        page = strips[n:n + args.per]
        im = Image.new("RGB", (cols * tw, sum(p.height for p in page)), "black")
        yy = 0
        for p in page:
            im.paste(p, (0, yy))
            yy += p.height
        path = SHEETS / f"{args.name}_{n // args.per + 1:02d}.jpg"
        im.save(path, quality=85)
        print(path)


# ---------- нарезка и деление ----------

def cut(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "SOURCE.txt").write_text("YouTube, ссылки и время — data/annotations/yt_segments.csv. Права у авторов роликов: только "
                                    "исследование, не публикуем, лица не распознаём.\n", encoding="utf-8")
    bad = 0
    for r in read(SEGS):
        dst = OUT / f"{r['clip_id']}.mp4"
        if dst.exists():
            continue
        a, b = max(0.0, float(r["cam_start_s"])), float(r["cam_end_s"])
        cmd = [sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "--js-runtimes", "node", "-f",
               "bv*[height<=720][vcodec^=avc1]/bv*[height<=720]/b[height<=720]", "--download-sections", f"*{a}-{b}",
               "--force-keyframes-at-cuts", "--remux-video", "mp4", "-o", str(dst.with_suffix(".%(ext)s")),
               f"https://www.youtube.com/watch?v={r['video_id']}"]
        ok = subprocess.run(cmd).returncode == 0 and dst.exists()
        bad += not ok
        print(f"{r['clip_id']}: {'ок' if ok else 'ОШИБКА'}", flush=True)
        time.sleep(args.sleep)
    total = sum(f.stat().st_size for f in OUT.glob("*.mp4"))
    print(f"готово, ошибок {bad}; на диске {total / 1e6:.0f} МБ")


def review(args) -> None:
    """Лист кадров скачанного куска; --start/--end — секунды исходного ролика, чтобы приблизить момент кражи."""
    import cv2
    import numpy as np
    SHEETS.mkdir(parents=True, exist_ok=True)
    want, strips = [i for i in args.ids.split(",") if i], []
    for r in read(SEGS):
        path = OUT / f"{r['clip_id']}.mp4"
        if (want and r["video_id"] not in want) or not path.exists():
            continue
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        t0, dur = float(r["cam_start_s"]), cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        a, b = max(0.0, args.start - t0), min(dur - 0.2, args.end - t0)
        tiles = []
        for t in np.linspace(a, b, args.frames):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, f = cap.read()
            f = cv2.resize(f, (240, 135)) if ok else np.zeros((135, 240, 3), np.uint8)
            cv2.rectangle(f, (0, 0), (46, 14), (0, 0, 0), -1)
            cv2.putText(f, f"{t0 + t:.1f}", (2, 11), 0, 0.4, (0, 255, 0), 1)
            tiles.append(f)
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 8)
        head = np.zeros((16, 8 * 240, 3), np.uint8)
        cv2.putText(head, r["clip_id"], (3, 12), 0, 0.45, (0, 255, 255), 1)
        strips.append(np.vstack([head] + [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
    for n in range(0, len(strips), args.per):
        path = SHEETS / f"{args.name}_{n // args.per + 1:02d}.jpg"
        cv2.imencode(".jpg", np.vstack(strips[n:n + args.per]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(path))
        print(path)


def sources(args) -> None:
    """Часть 2 в docs/SOURCES.txt: название, канал, дата, лицензия, ссылка и использованный кусок каждого ролика."""
    segs, cand = read(SEGS), {r["video_id"]: r for r in read(CAND)}
    out, kinds, n = [], {"theft": "КРАЖИ", "vandalism": "ВАНДАЛИЗМ"}, 0
    with ydl(skip_download=True) as y:
        for typ, head in kinds.items():
            rows = [r for r in segs if r["type"] == typ]
            out += ["", f"{head} ({len(rows)})", ""]
            for r in rows:
                n += 1
                url = f"https://www.youtube.com/watch?v={r['video_id']}"
                i = y.extract_info(url, download=False) or {}
                c, d = cand.get(r["video_id"], {}), i.get("upload_date") or ""
                date = f"{d[6:]}.{d[4:6]}.{d[:4]}" if len(d) == 8 else "не указана"
                out += [f"{n}. {i.get('title') or c.get('title') or 'название недоступно'}",
                        f"   Канал: {i.get('channel') or c.get('channel') or 'не указан'}. Опубликовано: {date}.",
                        f"   {url}",
                        f"   Взят кусок {float(r['cam_start_s']):.0f}-{float(r['cam_end_s']):.0f} с. "
                        f"Лицензия: {i.get('license') or 'стандартная лицензия YouTube'}.", ""]
                time.sleep(args.sleep)
    text = SOURCES.read_text(encoding="utf-8")
    head = text[:text.index(MARK)]
    note = ("Права — у авторов каналов. Берём короткие куски записей с камер наблюдения только для исследования: видео и\n"
            "кадры не публикуем, лица не распознаём. Ролики, которые посмотрели и не взяли, —\n"
            "data/annotations/yt_rejected.csv; их на диске нет.\n")
    SOURCES.write_text(f"{head}{MARK}\n{'=' * len(MARK)}\n\n{note}" + "\n".join(out).rstrip() + "\n", encoding="utf-8")
    print(f"роликов {n} -> {SOURCES.relative_to(ROOT)}")


def split(args) -> None:
    """dev/test по случаю, поровну внутри типа; порядок — хэш имени случая. Уже назначенные не меняются."""
    rows = read(SEGS)
    done = {r["incident"]: r["split"] for r in rows if r["split"]}
    kind = {r["incident"]: r["type"] + ("/camera" if r["object"] == "camera" else "") for r in rows}   # порча камеры — отдельно
    for typ in sorted(set(kind.values())):
        inc = {i for i, k in kind.items() if k == typ}
        n = {s: sum(done.get(i) == s for i in inc) for s in ("dev", "test")}
        for i in sorted(inc - set(done), key=lambda z: hashlib.sha256(f"yt-v1-{z}".encode()).hexdigest()):
            s = "test" if n["test"] <= n["dev"] else "dev"
            done[i] = s
            n[s] += 1
        print(typ, n)
    for r in rows:
        r["split"] = done[r["incident"]]
    write(SEGS, SEG_FIELDS, rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("search"); p.add_argument("--n", type=int, default=25)
    p = sub.add_parser("sheets"); p.add_argument("--ids", required=True); p.add_argument("--name", default="sheet")
    p.add_argument("--per", type=int, default=5); p.add_argument("--frames", type=int, default=16)
    p.add_argument("--start", type=float, default=0); p.add_argument("--end", type=float, default=1e9)
    p = sub.add_parser("review"); p.add_argument("--ids", default=""); p.add_argument("--name", default="review")
    p.add_argument("--per", type=int, default=2); p.add_argument("--frames", type=int, default=24)
    p.add_argument("--start", type=float, default=0); p.add_argument("--end", type=float, default=1e9)
    sub.add_parser("cut"); sub.add_parser("sources"); sub.add_parser("split")
    for q in sub.choices.values():
        q.add_argument("--sleep", type=float, default=1.0, help="пауза между запросами, с")
    args = ap.parse_args()
    {"search": search, "sheets": sheets, "review": review, "cut": cut, "sources": sources, "split": split}[args.cmd](args)


if __name__ == "__main__":
    main()
