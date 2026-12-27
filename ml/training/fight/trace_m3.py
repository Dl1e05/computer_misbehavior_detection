"""M3 J, шаг 1: трассировка ступени 2 на эпизодах M2 — один проход видео, дальше всё на признаках (FIGHT_UBI.md «M3 J»).

Система — fight-m2m3-1.0.0 как есть (cameras.yaml, без сканирования). На каждом вызове ступени 2 (раз в секунду на
каждом неподтверждённом эпизоде подозрения) пишем: время, эпизод, группу, оценку M3 1.0.0 (r2plus1d_18) и признаки
Swin3D-T (768, Kinetics-400, заморожена) по ТОМУ ЖЕ окну и кропу 224, что увидит J в работе. Ступень 2 при
трассировке ничего не подтверждает (возвращает 0) — поэтому каждый эпизод проверяется всю свою жизнь, а жизнь
эпизода от ступени 2 не зависит (confirm_hits 1). Значит, для ЛЮБОЙ головы и порога подтверждение = первый вызов
эпизода с оценкой >= порога — события J на dev считаются точно, без новых прогонов (train_j.py --sim).

    python training/fight/trace_m3.py --set ubi_dev      # ~1.7 ч
    python training/fight/trace_m3.py --set meva_dev     # ~20 мин
    python training/fight/trace_m3.py --set rwf          # ~25 мин (RWF dev: train + val M2)
    python training/fight/trace_m3.py --set meva_mine    # ~50 мин
    python training/fight/trace_m3.py --set ubi_train    # ~5 ч (38 ч видео)
    python training/fight/trace_m3.py --set meva_mine2   # J2: ~46 ч помещений MEVA
    python training/fight/trace_m3.py --set ubi_dev --limit 2   # проверка
    python training/fight/trace_m3.py --files data/demo/cam-hall.mp4 data/demo/cam-fall.avi --name demo  # V9: любые ролики

Выход: data/processed/fight/trace_j/<set>/<video_id>.npz (t, ep, grp, p0, x, ok; dur, susp_t; с V9 ещё npers —
людей в кадре, ar — max ширина/высота рамок группы, gh — max высота рамки группы в долях кадра, fw, fh — кадр). Готовые ролики
пропускаются — прогон можно прервать и продолжить той же командой.
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_events import load_yaml, rule_params  # noqa: E402
from vision.eval.datasets import read_manifest  # noqa: E402

OUT = Path(os.environ.get("FIGHT_TRACE_DIR", ROOT / "data" / "processed" / "fight" / "trace_j"))
SETS = ("ubi_dev", "meva_dev", "rwf", "meva_mine", "ubi_train", "meva_mine2")


def rows_for(name: str) -> list:
    """Ролики набора: video_id, file, crop."""
    if name in ("ubi_dev", "meva_dev", "rwf"):
        man = [r for r in read_manifest(ROOT / "data" / "manifest.csv") if r.task == "fight" and r.split == "dev"]
        if name == "ubi_dev":
            keep = set((ROOT / "data/splits/fight_ubi_dev.txt").read_text(encoding="utf-8").split())
            return [r for r in man if r.video_id in keep]
        if name == "meva_dev":
            return [r for r in man if r.source.startswith("meva")]
        keep = set()
        for s in ("train", "val"):
            keep |= set((ROOT / f"data/splits/fight_m2_{s}.txt").read_text(encoding="utf-8").split())
        return [r for r in man if r.video_id in keep]
    if name == "meva_mine":
        return [SimpleNamespace(video_id="mevamine-" + r["name"].lower(), file=r["file"], crop="")
                for r in csv.DictReader((ROOT / "data/raw/meva/selection.csv").open(encoding="utf-8"))
                if r["role"] == "mine"]
    if name == "meva_mine2":                                   # J2: помещения MEVA (scripts/fetch_meva_indoor.py)
        return [SimpleNamespace(video_id="mevamine2-" + r["name"].lower(), file=r["file"], crop="")
                for r in csv.DictReader((ROOT / "data/raw/meva/selection_mine2.csv").open(encoding="utf-8"))
                if (ROOT / r["file"]).exists()]
    if name == "ubi_train":
        st = {r["video_id"]: r["status"]
              for r in csv.DictReader((ROOT / "data/annotations/ubi_fight_status.csv").open(encoding="utf-8"))}
        return [SimpleNamespace(video_id=r["video_id"], file=r["file"], crop="")
                for r in csv.DictReader((ROOT / "data/splits/fight_ubi_roles.csv").open(encoding="utf-8"))
                if r["role"] == "train" and (r["label"] != "fight" or st.get(r["video_id"]) == "done")]
    raise ValueError(name)


class Recorder:
    """Подменяет ступень 2 одного правила fight: пишет вызов, возвращает 0 (не подтверждает)."""
    needs_images = True

    def __init__(self, base, swin, rule, cam: str, sink: list):
        self.base, self.swin, self.rule, self.cam, self.sink = base, swin, rule, cam, sink

    def score(self, window, group, window_s=None) -> float:
        p0 = self.base.score(window, group, window_s)
        clip = self.swin.clip(window, group)
        ep = self.rule._episode_for(group)
        x = self.swin.features(clip) if clip is not None else None
        last = window[-1]
        bx = [last.boxes[t] for t in group if t in last.boxes]
        ar = max(((b[2] - b[0]) / max(b[3] - b[1], 1e-6) for b in bx), default=0.0)
        gh = max((b[3] - b[1] for b in bx), default=0.0)
        self.sink.append((self.cam, last.ts, ep.episode_id if ep else "", ",".join(map(str, group)), p0, x,
                          len(last.boxes), ar, gh))
        return 0.0


def swin_backbone():
    """Swin3D-T Kinetics-400 без головы, как в работе J (VideoFightScorer, FP16, кроп 224)."""
    import torch
    from torch import nn

    from vision.analytics.fight_video import ARCHS, VideoFightScorer, build_model

    s = VideoFightScorer.__new__(VideoFightScorer)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s.arch, s.size, s.fuse, s.head = "swin3d_t", ARCHS["swin3d_t"][0], None, None
    s.model = build_model(pretrained=True, arch="swin3d_t")
    s.model.head = nn.Identity()
    s.model = s.model.to(dev).eval()
    s.half = dev.type == "cuda"
    if s.half:
        s.model.half()
    s.dev, s._torch = dev, torch
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=SETS)
    ap.add_argument("--files", nargs="+", help="любые ролики (V9: демо, новые данные): путь (id = имя файла) "
                                               "или id=путь; @список.txt — строки из файла")
    ap.add_argument("--name", default="files", help="папка трассы для --files")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--fps", type=float, default=8.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    from vision.rules.fight import FightRule
    from vision.runtime.bus import FrameBus
    from vision.runtime.pipeline import Pipeline

    if args.files and len(args.files) == 1 and args.files[0].startswith("@"):
        args.files = Path(args.files[0][1:]).read_text(encoding="utf-8").split()
    if bool(args.set) == bool(args.files):
        ap.error("нужно ровно одно: --set или --files")
    out = OUT / (args.set or args.name)
    out.mkdir(parents=True, exist_ok=True)
    rows = (rows_for(args.set) if args.set else
            [SimpleNamespace(video_id=f.split("=", 1)[0] if "=" in f else Path(f).stem,
                             file=f.split("=", 1)[1] if "=" in f else f, crop="") for f in args.files])
    todo = [r for r in rows if not (out / f"{r.video_id}.npz").exists()]
    if args.limit:
        todo = todo[:args.limit]
    params = rule_params("fight", None, [])                      # 1.0.0 из cameras.yaml, без сканирования
    assert not params.get("scan_every_s") and int(params.get("confirm_hits", 1)) == 1, params
    print(f"{args.set or args.name}: роликов {len(rows)}, осталось {len(todo)}; правило {params}", flush=True)
    app, swin, shared = load_yaml("app.yaml"), swin_backbone(), None
    t_start, n_calls = time.monotonic(), 0
    for i in range(0, len(todo), args.chunk):
        chunk = todo[i:i + args.chunk]
        cams = [{"id": r.video_id, "source": r.file, "process_fps": args.fps, "realtime": False,
                 "crop": [float(x) for x in r.crop.split(",")] if r.crop else None,
                 "hold_last_s": 0.0, "rules": {"fight": params}} for r in chunk]
        node = Pipeline(app, cams, {}, ROOT, fast=True, faces=False, mqtt=False, shared=shared)
        shared = shared or node
        sink: list = []
        for cid, rs in node.rules.items():
            for rule in rs:
                if isinstance(rule, FightRule):
                    rule.confirm_scorer = Recorder(rule.confirm_scorer, swin, rule, cid, sink)
        first, last, susp, frame_size = {}, {}, defaultdict(list), {}
        bus = FrameBus(node.sources, drop_old=False).start()
        try:
            while not bus.done:
                for o in node.process(bus.next_batch(timeout=1.0)):
                    vid = o.frame.camera_id
                    t0 = first.setdefault(vid, o.frame.ts)
                    if vid not in frame_size and getattr(o.frame, "image", None) is not None:
                        frame_size[vid] = o.frame.image.shape[1::-1]
                    last[vid] = (o.frame.ts - t0).total_seconds()
                    for e in o.events:
                        if e.incident_type == "fight" and e.event_type == "suspicion":
                            susp[vid].append(round((e.occurred_at - t0).total_seconds(), 3))
        finally:
            bus.stop()
            node.close()
        by = defaultdict(list)
        for rec in sink:
            by[rec[0]].append(rec)
        for r in chunk:
            recs, t0 = by.get(r.video_id, []), first.get(r.video_id)
            x = np.zeros((len(recs), 768), np.float16)
            ok = np.zeros(len(recs), bool)
            for j, rec in enumerate(recs):
                if rec[5] is not None:
                    x[j], ok[j] = rec[5], True
            fw, fh = frame_size.get(r.video_id, (0, 0))
            np.savez(out / f"{r.video_id}.npz",
                     t=np.array([round((rec[1] - t0).total_seconds(), 3) for rec in recs], np.float32),
                     ep=np.array([rec[2] for rec in recs]), grp=np.array([rec[3] for rec in recs]),
                     p0=np.array([rec[4] for rec in recs], np.float32), x=x, ok=ok,
                     dur=np.float32(last.get(r.video_id, 0.0)), susp_t=np.array(susp.get(r.video_id, []), np.float32),
                     npers=np.array([rec[6] for rec in recs], np.int16),
                     ar=np.array([rec[7] for rec in recs], np.float32),
                     gh=np.array([rec[8] / fh if fh else 0.0 for rec in recs], np.float32),
                     fw=np.int32(fw), fh=np.int32(fh))
            n_calls += len(recs)
        el = time.monotonic() - t_start
        done = min(i + args.chunk, len(todo))
        print(f"  {done}/{len(todo)} роликов, вызовов M3 {n_calls}, {el / 60:.0f} мин, "
              f"осталось ~{el / done * (len(todo) - done) / 60:.0f} мин", flush=True)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
