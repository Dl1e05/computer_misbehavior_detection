"""Проверка утечки dev/test в обучающие данные — общий шаг пайплайна (ТЗ 5.2, D6).

Публичные датасеты огня собраны друг из друга (FASDD содержит D-Fire, FURG, FIRESENSE; IFireSmoke — D-Fire
и FURG), поэтому утечка появляется с каждым новым источником. Проверяем не «добавки», а ВСЁ, на чём реально
учимся: каждую картинку из списков train/val сравниваем с эталоном — кадрами (1 в секунду) всех роликов задачи
из манифеста (dev и test всех версий). Картинки image-test (`test:` в data.yaml) — только по флагу image_test:
у D-Fire авторский train/test пересекается сам с собой (7.5 тыс. картинок train с cos >= 0.95 к test, 01.12),
выкинуть их = потерять 80% обучения; поэтому mAP на D-Fire test — число для сравнения с литературой,
а честная оценка — по событиям на роликах, и её эталон защищаем строго.

Похожесть — косинус эмбеддингов ResNet-18 (ImageNet), cos >= drop_cos -> картинка считается утечкой.
Эмбеддинги кэшируются на диск кусками (ключ: путь + размер + время изменения файла; для кадров — ролик@кадр),
поэтому повторная проверка идёт за секунды, а оборванная продолжается с того же места.

    python scripts/check_leaks.py --data training/fire/data_v4.yaml       # отчёт
    training/fire/train.py вызывает clean_lists() сам: учимся только на чистых списках
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np

DROP_COS = 0.90       # проверено глазами 01.12: >= 0.90 к кадру ролика — тот же кадр; 0.85–0.88 — уже другие сцены
CHUNK = 2048


def file_key(p: Path) -> str:
    st = p.stat()
    return f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"


class EmbCache:
    """Хранилище эмбеддингов: index.json (ключ -> [shard, строка]) + shard_XXXX.npy (float16)."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        idx = root / "index.json"
        self.index: dict[str, list[int]] = json.loads(idx.read_text(encoding="utf-8")) if idx.exists() else {}
        self._shards: dict[int, np.ndarray] = {}

    def _next_shard(self) -> int:
        return 1 + max((v[0] for v in self.index.values()), default=-1)

    def add(self, keys: list[str], feats: np.ndarray) -> None:
        s = self._next_shard()
        np.save(self.root / f"shard_{s:04d}.npy", feats.astype(np.float16))
        for i, k in enumerate(keys):
            self.index[k] = [s, i]
        tmp = self.root / "index.json.tmp"                  # индекс пишем атомарно: обрыв не портит кэш
        tmp.write_text(json.dumps(self.index), encoding="utf-8")
        tmp.replace(self.root / "index.json")

    def get(self, keys: list[str]) -> np.ndarray:
        out = np.zeros((len(keys), 512), np.float32)
        for i, k in enumerate(keys):
            s, r = self.index[k]
            if s not in self._shards:
                self._shards[s] = np.load(self.root / f"shard_{s:04d}.npy")
            out[i] = self._shards[s][r]
        return out


class Embedder:
    def __init__(self, dev: str | None = None):
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        self.torch = torch
        self.dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
        self.m = m.eval().to(self.dev)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

    def __call__(self, bgr_list: list[np.ndarray]) -> np.ndarray:
        import cv2

        x = np.stack([cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2RGB), (224, 224)) for b in bgr_list])
        t = self.torch.from_numpy(x).to(self.dev).permute(0, 3, 1, 2).float() / 255
        with self.torch.no_grad():
            f = self.m((t - self.mean) / self.std)
        return self.torch.nn.functional.normalize(f, dim=1).cpu().numpy()


def embed_missing(cache: EmbCache, items: Iterable[tuple[str, Callable[[], np.ndarray | None]]],
                  embedder: Callable[[list[np.ndarray]], np.ndarray] | None = None, log=print) -> None:
    """items: (ключ, функция чтения картинки). Считает только то, чего нет в кэше; сохраняет кусками."""
    todo = [(k, f) for k, f in items if k not in cache.index]
    if not todo:
        return
    embedder = embedder or Embedder()
    for c in range(0, len(todo), CHUNK):
        keys, ims = [], []
        for k, f in todo[c:c + CHUNK]:
            im = f()
            if im is not None:
                keys.append(k)
                ims.append(im)
        feats = np.concatenate([embedder(ims[b:b + 128]) for b in range(0, len(ims), 128)]) if ims else np.zeros((0, 512))
        cache.add(keys, feats)
        log(f"  эмбеддинги: {min(c + CHUNK, len(todo))}/{len(todo)}")


def _read_img(p: Path):
    import cv2

    return lambda: cv2.imread(str(p))


class _Frames:
    """Один открытый ролик на все его кадры (кадры запрашиваются по порядку)."""
    file: Path | None = None
    cap = None

    @classmethod
    def read(cls, file: Path, i: int):
        import cv2

        if cls.file != file:
            if cls.cap is not None:
                cls.cap.release()
            cls.file, cls.cap = file, cv2.VideoCapture(str(file))
        cls.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cls.cap.read()
        return fr if ok else None


def _read_frame(file: Path, i: int):
    return lambda: _Frames.read(file, i)


def reference_items(ml: Path, task: str, image_tests: list[Path], step_s: float = 1.0) -> Iterator[tuple[str, str, Callable]]:
    """(ключ кэша, подпись для отчёта, чтение) — кадры роликов задачи (dev+test) и картинки image-test."""
    import cv2

    from vision.eval.datasets import read_manifest

    for r in read_manifest(ml / "data" / "manifest.csv"):
        if r.task != task:
            continue
        f = ml / r.file
        cap = cv2.VideoCapture(str(f))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        st = f.stat()
        for i in range(0, n, max(1, int(round(fps * step_s)))):
            yield f"{r.video_id}@{i}|{st.st_size}|{int(st.st_mtime)}", f"{r.video_id}@{i} ({r.split})", _read_frame(f, i)
    for lst in image_tests:
        for line in lst.read_text(encoding="utf-8").splitlines():
            if line.strip():
                p = Path(line.strip())
                yield file_key(p), f"image-test:{p.name}", _read_img(p)


@dataclass
class Hit:
    image: str
    cos: float
    ref: str


def nearest(cache: EmbCache, cand_keys: list[str], ref_keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    ref = cache.get(ref_keys)
    best = np.zeros(len(cand_keys), np.float32)
    arg = np.zeros(len(cand_keys), np.int64)
    if not ref_keys:                                   # нет эталона — нечему утекать
        return best - 1, arg
    for s in range(0, len(cand_keys), 1024):
        sim = cache.get(cand_keys[s:s + 1024]) @ ref.T
        arg[s:s + 1024] = sim.argmax(1)
        best[s:s + 1024] = sim[np.arange(len(sim)), arg[s:s + 1024]]
    return best, arg


def data_lists(data_yaml: Path, ml: Path) -> tuple[dict, dict[str, list[Path]], list[Path]]:
    """cfg, {split: [txt-списки train/val]}, [txt-списки image-test]."""
    import yaml

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = Path(cfg["path"]) if Path(cfg["path"]).is_absolute() else ml / cfg["path"]
    as_list = lambda v: v if isinstance(v, list) else [v]  # noqa: E731
    lists = {s: [base / x for x in as_list(cfg[s])] for s in ("train", "val")}
    tests = [base / x for x in as_list(cfg["test"])] if cfg.get("test") else []
    return cfg, lists, tests


def check(data_yaml: Path, ml: Path, task: str = "fire", drop_cos: float = DROP_COS, log=print,
          image_test: bool = False) -> dict:
    """Сравнивает все картинки train/val с эталоном. -> {"hits": {txt: [Hit]}, "counts": {txt: n}, ...}."""
    _, lists, tests = data_lists(data_yaml, ml)
    tests = tests if image_test else []
    cache = EmbCache(ml / "data" / "processed" / "leak_cache")
    refs = list(reference_items(ml, task, tests))
    log(f"эталон: {len(refs)} (кадры роликов {task} dev+test, image-test {[t.name for t in tests]})")
    embed_missing(cache, ((k, f) for k, _, f in refs), log=log)
    refs = [r for r in refs if r[0] in cache.index]               # нечитаемые кадры пропускаем
    out = {"hits": {}, "counts": {}, "drop_cos": drop_cos, "n_ref": len(refs)}
    for split, txts in lists.items():
        for txt in txts:
            paths = [Path(x.strip()) for x in txt.read_text(encoding="utf-8").splitlines() if x.strip()]
            keys = [file_key(p) for p in paths]
            embed_missing(cache, zip(keys, (_read_img(p) for p in paths)), log=log)
            ok = [i for i, k in enumerate(keys) if k in cache.index]
            best, arg = nearest(cache, [keys[i] for i in ok], [r[0] for r in refs])
            rel = str(txt.relative_to(ml)) if txt.is_relative_to(ml) else str(txt)
            out["counts"][rel] = len(paths)
            out["hits"][rel] = sorted((Hit(str(paths[ok[j]]), float(best[j]), refs[arg[j]][1])
                                       for j in np.where(best >= drop_cos - 0.05)[0]), key=lambda h: -h.cos)
            n = sum(h.cos >= drop_cos for h in out["hits"][rel])
            log(f"{split:5s} {rel}: {len(paths)} картинок, утечка (cos >= {drop_cos}): {n}")
    return out


def write_report(res: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["list", "cos", "image", "nearest_ref", "leak"])
        for lst, hits in res["hits"].items():
            for h in hits:
                w.writerow([lst, f"{h.cos:.3f}", h.image, h.ref, int(h.cos >= res["drop_cos"])])


def clean_lists(res: dict, ml: Path, out_dir: Path, data_cfg: dict) -> tuple[dict, int]:
    """Пишет списки без утечки в out_dir; -> (cfg с этими списками, сколько картинок выкинуто)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg, dropped = dict(data_cfg), 0
    base = Path(cfg["path"])
    for split in ("train", "val"):
        new = []
        for x in (cfg[split] if isinstance(cfg[split], list) else [cfg[split]]):
            txt = base / x
            rel = str(txt.relative_to(ml)) if txt.is_relative_to(ml) else str(txt)
            bad = {h.image for h in res["hits"].get(rel, []) if h.cos >= res["drop_cos"]}
            lines = [l for l in txt.read_text(encoding="utf-8").splitlines() if l.strip()]
            keep = [l for l in lines if str(Path(l.strip())) not in bad]
            dropped += len(lines) - len(keep)
            name = hashlib.sha1(rel.encode()).hexdigest()[:8] + "_" + txt.name.replace(".txt", ".noleak.txt")
            (out_dir / name).write_text("\n".join(keep) + "\n", encoding="utf-8")
            new.append(str((out_dir / name).resolve()))
        cfg[split] = new
    return cfg, dropped
