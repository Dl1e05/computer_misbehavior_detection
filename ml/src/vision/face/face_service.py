"""FaceService: из набора кропов одного трека — лицо этого человека (не соседа) и его embedding.

Сам по себе сервис ничего не решает о приватности: вызывать его можно ТОЛЬКО из
ParticipantCollector (после подтверждённого события) и из scripts/enroll_faces.py.
Тест test_face.py::test_privacy_* следит, что в обычном потоке вызовов 0.

Вектор: 512 чисел ArcFace (w600k_r50 из buffalo_l), normed_embedding — длина 1,
косинусное сходство = скалярное произведение. Версия вектора — model_version;
BE не сравнивает векторы разных версий.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import cv2
import numpy as np

from vision.face.quality import QualityParams, face_quality

NO_USABLE_FACE = "no_usable_face"


@dataclass
class FaceResult:
    quality: float | str                    # 0..1 или "no_usable_face"
    embedding: np.ndarray | None = None     # (512,), float32, норма 1
    jpeg: bytes | None = None               # снимок лица (с полями), для хранилища
    reason: str | None = None               # почему нет лица: no_crops / no_face / too_small / ...
    checked: int = 0                        # сколько кропов просмотрели
    rejected: dict[str, int] = field(default_factory=dict)
    used: int = 0                           # из скольких кадров усреднён вектор

    @property
    def usable(self) -> bool:
        return self.embedding is not None


def face_jpeg(image: np.ndarray, bbox, margin: float = 0.3, quality: int = 90) -> bytes:
    """Вырезает лицо с полями (margin от размера) и кодирует в JPEG."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    roi = image[max(0, int(y1 - my)):min(h, int(y2 + my)), max(0, int(x1 - mx)):min(w, int(x2 + mx))]
    ok, buf = cv2.imencode(".jpg", roi, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


@dataclass
class _Seen:
    face: object
    quality: float
    image: np.ndarray
    emb: np.ndarray
    weight: float                           # насколько лицо близко к середине кропа, 0.05..1


def _centrality(face, image: np.ndarray) -> float:
    x1, _, x2, _ = [float(v) for v in face.bbox]
    half = image.shape[1] / 2
    return max(0.05, 1.0 - abs((x1 + x2) / 2 - half) / half)


def _own_group(seen: list[_Seen], same_sim: float, mixed_ratio: float) -> tuple[list[_Seen], bool]:
    """(лица участника, неоднозначно ли). Группы — связные компоненты по сходству >= same_sim."""
    vecs = np.stack([s.emb for s in seen])
    linked = vecs @ vecs.T >= same_sim
    group = [-1] * len(seen)
    n = 0
    for i in range(len(seen)):
        if group[i] >= 0:
            continue
        stack, group[i] = [i], n
        while stack:
            for j in np.flatnonzero(linked[stack.pop()]):
                if group[j] < 0:
                    group[j] = n
                    stack.append(int(j))
        n += 1
    weights = np.zeros(n)
    for s, g in zip(seen, group):
        weights[g] += s.weight
    order = np.argsort(-weights)
    own = [s for s, g in zip(seen, group) if g == order[0]]
    mixed = n > 1 and weights[order[1]] >= mixed_ratio * weights[order[0]]
    return own, mixed


class FaceService:
    def __init__(self, app, model_version: str = "insightface-buffalo_l-1.0",
                 quality: QualityParams | None = None, min_quality: float = 0.0, max_crops: int = 16,
                 same_person_sim: float = 0.35, mixed_ratio: float = 0.7, average_top: int = 5):
        """app — объект с методом get(image) -> [face] (InsightFace FaceAnalysis или заглушка)."""
        self.app = app
        self.model_version = model_version
        self.qp = quality or QualityParams()
        self.min_quality = min_quality
        self.max_crops = max_crops
        self.same_person_sim = same_person_sim   # лица кропов с таким сходством — один человек
        self.mixed_ratio = mixed_ratio           # второй человек почти так же «свой» -> mixed_faces
        self.average_top = average_top           # из скольких лучших кадров усредняем вектор
        self.calls = 0                      # сколько раз запускали поиск лиц (для теста приватности)

    @classmethod
    def from_config(cls, cfg: dict) -> "FaceService":
        from insightface.app import FaceAnalysis

        device = cfg.get("device", 0)
        providers = (["CPUExecutionProvider"] if device == "cpu"
                     else ["CUDAExecutionProvider", "CPUExecutionProvider"])
        app = FaceAnalysis(name=cfg.get("model", "buffalo_l"), providers=providers,
                           allowed_modules=["detection", "recognition"])   # без пола/возраста
        det = int(cfg.get("det_size", 320))
        app.prepare(ctx_id=-1 if device == "cpu" else int(device), det_size=(det, det))
        qp = QualityParams(**{k: v for k, v in (cfg.get("quality") or {}).items()})
        return cls(app, cfg.get("model_version", "insightface-buffalo_l-1.0"), qp,
                   float(cfg.get("min_quality", 0.0)), int(cfg.get("max_crops", 16)),
                   float(cfg.get("same_person_sim", 0.35)), float(cfg.get("mixed_ratio", 0.7)),
                   int(cfg.get("average_top", 5)))

    def best_face(self, images: Iterable[np.ndarray], others: Iterable[np.ndarray] = ()) -> FaceResult:
        """Лицо ОДНОГО участника из кропов его трека.

        В кроп попадают и соседи (драка, толпа), поэтому «самое качественное лицо» может быть чужим.
        Порядок: все пригодные лица -> группы «один человек» по сходству векторов -> группа, которая
        чаще и ближе к середине кропа (рамка построена вокруг участника). Две группы почти наравне —
        mixed_faces: лучше без лица, чем искать в Базе не того человека.
        Вектор — среднее лучших кадров группы (устойчивее одного кадра), снимок — лучший кадр.

        others — уже найденные лица других участников того же события: на этих кадрах они точно чужие.
        """
        images = [im for im in images if im is not None and im.size]
        if not images:
            return FaceResult(NO_USABLE_FACE, reason="no_crops")
        if len(images) > self.max_crops:                     # равномерно прореживаем
            idx = np.linspace(0, len(images) - 1, self.max_crops).round().astype(int)
            images = [images[i] for i in idx]
        self.calls += 1
        seen: list[_Seen] = []
        rejected: dict[str, int] = {}
        for im in images:
            im, faces = self._detect(im)
            if not faces:
                rejected["no_face"] = rejected.get("no_face", 0) + 1
            for f in faces:
                q, why = face_quality(f, im, self.qp)
                emb = getattr(f, "normed_embedding", None)
                if why is None and q < self.min_quality:
                    why = "low_quality"
                if why is None and emb is None:              # распознавание не отработало
                    why = "no_embedding"
                if why:
                    rejected[why] = rejected.get(why, 0) + 1
                    continue
                seen.append(_Seen(f, q, im, np.asarray(emb, dtype=np.float32).reshape(-1), _centrality(f, im)))
        if not seen:
            reason = max(rejected, key=rejected.get) if rejected else "no_face"
            return FaceResult(NO_USABLE_FACE, reason=reason, checked=len(images), rejected=rejected)
        others = [np.asarray(o, dtype=np.float32).reshape(-1) for o in others]
        if others:
            seen = [s for s in seen if max(float(s.emb @ o) for o in others) < self.same_person_sim]
            if not seen:
                return FaceResult(NO_USABLE_FACE, reason="mixed_faces", checked=len(images), rejected=rejected)
        own, mixed = _own_group(seen, self.same_person_sim, self.mixed_ratio)
        if mixed:
            rejected["mixed_faces"] = len(seen)
            return FaceResult(NO_USABLE_FACE, reason="mixed_faces", checked=len(images), rejected=rejected)
        own.sort(key=lambda s: s.quality, reverse=True)
        top = own[:self.average_top]
        emb = np.sum([s.emb * s.quality for s in top], axis=0)
        emb = (emb / np.linalg.norm(emb)).astype(np.float32)
        best = own[0]
        return FaceResult(best.quality, emb, face_jpeg(best.image, best.face.bbox), checked=len(images),
                          rejected=rejected, used=len(top))

    def _detect(self, im: np.ndarray):
        """Лица в кропе. Кроп шире, чем выше, — человек лежит: если лица нет, ищем и в повёрнутом на 90°."""
        faces = self.app.get(im)
        if not faces and im.shape[1] > 1.3 * im.shape[0]:
            for code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
                turned = cv2.rotate(im, code)
                faces = self.app.get(turned)
                if faces:
                    return turned, faces
        return im, faces

    def enroll(self, image: np.ndarray, pick: str = "single") -> FaceResult:
        """Лицо с фото (не из потока камеры): для Базы лиц и офлайн-калибровки порога.

        pick="single" — База лиц: на фото должно быть ровно одно пригодное лицо;
        pick="center" — калибровка на датасетах вроде LFW: берём лицо ближе всех к центру
        (на заднем плане бывают другие люди).
        """
        self.calls += 1
        faces = self.app.get(image)
        if not faces:
            return FaceResult(NO_USABLE_FACE, reason="no_face", checked=1)
        scored = [(face_quality(f, image, self.qp), f) for f in faces]
        good = [(q, f) for (q, why), f in scored if why is None]
        if not good:
            return FaceResult(NO_USABLE_FACE, reason=scored[0][0][1], checked=1)
        if len(good) > 1 and pick == "single":
            return FaceResult(NO_USABLE_FACE, reason="several_faces", checked=1)
        h, w = image.shape[:2]

        def center_dist(item):
            x1, y1, x2, y2 = [float(v) for v in item[1].bbox]
            return ((x1 + x2) / 2 - w / 2) ** 2 + ((y1 + y2) / 2 - h / 2) ** 2

        q, f = min(good, key=center_dist)
        if q < self.min_quality:
            return FaceResult(NO_USABLE_FACE, reason="low_quality", checked=1)
        emb = np.asarray(f.normed_embedding, dtype=np.float32).reshape(-1)
        return FaceResult(q, emb, face_jpeg(image, f.bbox), checked=1)
