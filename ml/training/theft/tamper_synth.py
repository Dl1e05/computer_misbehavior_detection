"""Порча камеры на настоящих записях MEVA: наложенная порча с известным началом + ложные в час (OBJECTS_V1.md).

    python training/theft/tamper_synth.py --split dev                         # правило как в работе
    python training/theft/tamper_synth.py --split dev --set mode=blocks --tag blocks
    python training/theft/tamper_synth.py --split test ...                    # один раз в конце

Только процессор. Из каждого ролика берём 2 куска по 35 с (15 с нормы, потом порча); вид порчи перебираем по
кругу, случайность — от имени ролика, поэтому старое и новое правило видят одно и то же.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import zlib
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from vision.rules import RULES, RuleContext  # noqa: E402

KINDS = ["hand", "paper", "cover70", "paint", "blur_weak", "blur_strong", "shift10", "shift25", "shift50", "rot8", "rot25",
         "torch", "lights_off"]
HZ, NORMAL_S, BAD_S = 2, 15, 20
T0 = datetime(2026, 12, 19, tzinfo=timezone.utc)


def texture(rng, h, w, lo, hi, scale):
    small = rng.uniform(lo, hi, (max(2, h // scale), max(2, w // scale), 1)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)[..., None].repeat(3, 2)


def tamper(kind: str, rng_seed: int, im: np.ndarray, age_s: float) -> np.ndarray:
    """im — кадр 640 px; age_s — сколько секунд идёт порча. Параметры постоянны внутри куска."""
    rng = np.random.default_rng(rng_seed)
    h, w = im.shape[:2]
    f, jitter = im.astype(np.float32), np.random.default_rng(int(age_s * 100) + rng_seed)
    if kind == "hand":                                       # рука у объектива: темно, мягкие переходы, щели света
        out = texture(rng, h, w, 5, 55, 200) + texture(jitter, h, w, 0, 6, 160)
    elif kind == "paper":
        out = texture(rng, h, w, 110, 190, 120) + texture(rng, h, w, -12, 12, 12)
    elif kind == "cover70":
        out, cut = f.copy(), int(w * 0.7)
        cover = texture(rng, h, w, 20, 120, 150)
        if rng.random() < 0.5:
            out[:, :cut] = cover[:, :cut]
        else:
            out[:, w - cut:] = cover[:, w - cut:]
    elif kind == "paint":
        mask = np.zeros((h, w), np.float32)
        for _ in range(60):
            cv2.circle(mask, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(30, 90)), 1.0, -1)
        mask = cv2.GaussianBlur(mask, (21, 21), 0)[..., None]
        out = f * (1 - mask) + np.float32(rng.uniform(0, 200, 3)) * mask
    elif kind.startswith("blur"):
        out = cv2.GaussianBlur(f, (0, 0), 3.0 if kind == "blur_weak" else 9.0)
    elif kind.startswith("shift"):
        a = rng.uniform(0, 2 * np.pi)
        d = float(kind[5:]) / 100 * w
        m = np.float32([[1, 0, d * np.cos(a)], [0, 1, d * np.sin(a) * 0.6]])
        out = cv2.warpAffine(f, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    elif kind.startswith("rot"):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), float(kind[3:]) * (1 if rng.random() < 0.5 else -1), 1.15)
        out = cv2.warpAffine(f, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    elif kind == "torch":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * rng.uniform(0.3, 0.7), h * rng.uniform(0.3, 0.7)
        out = f * 0.5 + 420 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (0.33 * w) ** 2))[..., None]
    else:                                                    # lights_off: темно и шумно, но сцена та же
        out = f * 0.12 + jitter.normal(0, 3, f.shape).astype(np.float32) + 4
    return np.clip(out, 0, 255).astype(np.uint8)


def frames(path: Path, start_s: float = 0.0, length_s: float = 1e9):
    """Кадры HZ раз в секунду, 640 px по ширине."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 8
    step = max(1, round(fps / HZ))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_s * fps))
    n = 0
    while n / fps < length_s and cap.grab():
        if n % step == 0:
            ok, im = cap.retrieve()
            if ok:
                yield n / fps, cv2.resize(im, (640, round(640 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)
        n += 1


def run(rule, seq) -> list[tuple[float, str]]:
    out = []
    for t, im in seq:
        ctx = RuleContext("cam", T0 + timedelta(seconds=t), im.shape[1], im.shape[0], [], image=im)
        out += [(round(t, 1), d.extra["tamper_type"]) for d in rule.update(ctx)]
    return out


def youtube(params: dict) -> None:
    with (ROOT / "data/annotations/yt_segments.csv").open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["object"] == "camera" and r["split"] == "dev"]
    found = 0
    for r in rows:
        a, b = (float(r[k]) - float(r["cam_start_s"]) for k in ("act_start_s", "act_end_s"))
        ev = run(RULES["camera_tampering"]("cam", params), frames(ROOT / f"data/raw/youtube/{r['clip_id']}.mp4"))
        ok = any(a - 2 <= t <= b + 10 for t, _ in ev)
        found += ok
        print(f"{r['clip_id']} действие {a:.0f}-{b:.0f} с, события {ev} -> {'НАЙДЕНО' if ok else 'нет'}")
    print(f"YouTube dev: {found}/{len(rows)}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cv2.setNumThreads(2)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--tag", default="base")
    ap.add_argument("--youtube", action="store_true", help="настоящая порча камеры, YouTube dev (6 роликов)")
    ap.add_argument("--no-false", action="store_true", help="без замера ложных (быстрее)")
    args = ap.parse_args()
    params = {"hold_s": 3, **{k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)}}
    if args.youtube:
        return youtube(params)
    clips = sorted((ROOT / "data/raw/meva" / args.split).glob("*.mp4"))
    res, delays = defaultdict(list), []
    for i, clip in enumerate(clips):
        for j, kind in enumerate(KINDS):                     # каждый вид — на каждом втором ролике
            if (i + j) % 2:
                continue
            seed = zlib.crc32(f"{clip.name}{kind}".encode())
            start = 10 + seed % 230
            seq = ((t, tamper(kind, seed, im, t - NORMAL_S) if t >= NORMAL_S else im)
                   for t, im in frames(clip, start, NORMAL_S + BAD_S))
            ev = run(RULES["camera_tampering"]("cam", params), seq)
            hit = [t for t, _ in ev if NORMAL_S <= t <= NORMAL_S + 10]
            res[kind].append(bool(hit))
            if hit and kind != "lights_off":
                delays.append(hit[0] - NORMAL_S)
    false, hours = {}, 0.0
    if not args.no_false:
        for clip in clips:
            last = [0.0]

            def seq(c=clip):
                for t, im in frames(c):
                    last[0] = t
                    yield t, im
            ev = run(RULES["camera_tampering"]("cam", params), seq())
            hours += last[0] / 3600
            if ev:
                false[clip.name] = ev
    bad = [x for k, v in res.items() if k != "lights_off" for x in v]
    for k in KINDS:
        print(f"{k:12s} {sum(res[k]):3d}/{len(res[k])}")
    n = sum(map(len, false.values()))
    print(f"ИТОГО порча {sum(bad)}/{len(bad)} = {np.mean(bad):.1%}; свет выключили — сработало {sum(res['lights_off'])}/{len(res['lights_off'])}; "
          f"задержка p50 {np.median(delays):.1f} с; ложных {n} за {hours:.2f} ч {false}")
    (ROOT / f"reports/eval/tamper_synth_{args.split}_{args.tag}.json").write_text(json.dumps({
        "params": params, "found": {k: [sum(v), len(v)] for k, v in res.items()}, "recall": float(np.mean(bad)),
        "false": false, "hours": hours, "delay_p50_s": float(np.median(delays))}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
