"""Правила-плагины: общий контракт.

Новое правило = файл в rules/ с @register("имя") + строка в cameras.yaml.
Правило получает RuleContext на каждый кадр и возвращает список Detection.
Detection -> Event (event_id, model_version, run_id) делает Publisher (шаг 8).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

RULES: dict[str, type["Rule"]] = {}


def register(name):
    """Декоратор: @register("fall") кладёт класс в RULES под именем "fall"."""
    def deco(cls: type["Rule"]) -> type["Rule"]:
        if name in RULES:
            raise ValueError(f"Правило '{name}' уже зарегистрировано")
        RULES[name] = cls
        return cls
    return deco


@dataclass
class Participant:
    track_id: int
    bbox: tuple[float, float, float, float]   # доли 0–1 от ширины/высоты кадра
    confidence: float


@dataclass
class Learn:
    """Числа, по которым модель решила: для обучения на решениях оператора (vision/feedback). В BE не уходят."""
    space: str                                 # файл весов: признаки разных моделей не смешиваем
    x: Any                                     # вектор признаков
    raw: Any = None                            # вход модели (окна скелета)


@dataclass
class Detection:
    """Что нашло правило. Поля совпадают с Event из шага 8."""
    incident_type: str                         # zone_intrusion / fall / fight / fire
    event_type: str                            # detection / suspicion / confirmation
    camera_id: str
    occurred_at: datetime                      # UTC
    confidence: float
    participants: list[Participant] = field(default_factory=list)
    zone_id: str | None = None
    zone_version: int | None = None
    episode_id: str | None = None
    bbox: tuple[float, float, float, float] | None = None   # доли 0–1; для fire — рамка очага
    extra: dict[str, Any] = field(default_factory=dict)      # поля новых типов: line_id, direction, dwell_s, count, tamper_type
    learn: Learn | None = field(default=None, compare=False, repr=False)
    force: bool = field(default=False, compare=False)        # отправить, даже если слой обучения считает тревогу ложной
    faces: bool = field(default=True, compare=False)         # False — лица участников не снимать, даже если тип в FACE_EVENTS
    version_of: str | None = field(default=None, compare=False)   # чья версия правила пойдёт в model_version; None — incident_type


@dataclass
class RuleContext:
    camera_id: str
    ts: datetime                               # время кадра, UTC
    frame_w: int
    frame_h: int
    tracks: list                               # list[analytics.tracker.Track], bbox в пикселях
    session: int = 0
    poses: Any = None                          # {track_id: (17, 3)} — если правилу нужны poses
    objects: Any = None                        # list[Track] предметов (свой трекер), если правилу нужны objects
    object_names: Any = None                   # {cls: "backpack"/...} — имена классов COCO предметов
    image: Any = None                          # BGR-кадр — для правил/моделей, которым нужна картинка
    fire: Any = None                           # (N, 6) рамки модели огня; None — на этом кадре не запускалась
    fire_names: Any = None                     # {cls: "fire"/"smoke"} — имена классов модели огня

    def norm_bbox(self, bbox) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = bbox
        w, h = self.frame_w, self.frame_h
        return (min(max(x1 / w, 0.0), 1.0), min(max(y1 / h, 0.0), 1.0),
                min(max(x2 / w, 0.0), 1.0), min(max(y2 / h, 0.0), 1.0))


class Rule:
    """Базовый класс правила. Каждое правило наследуется от него."""
    incident_type: str = ""
    requires: set[str] = {"persons"}
    uses_zones: bool = False      # params["zones"]: список id -> объекты Zone (build_rules)
    uses_lines: bool = False      # params["lines"]: список id -> объекты Line

    def __init__(self, camera_id: str, params: dict[str, Any]):
        self.camera_id = camera_id
        self.params = params

    def prepare(self, ctx: RuleContext, stage: int) -> None:
        """Заранее заявить тяжёлую работу, чтобы посчитать её одной пачкой на все камеры. По умолчанию ничего.

        Конвейер зовёт prepare(ctx, 0) у всех камер пачки, потом у всех prepare(ctx, 1), потом update с тем же ctx.
        update обязан работать и без prepare, с тем же результатом.
        """

    def update(self, ctx: RuleContext) -> list[Detection]:
        """Вызывается на каждый кадр. Возвращает найденные события (обычно пусто)."""
        raise NotImplementedError

    def on_held(self, dets: list[Detection], quiet: bool) -> None:
        """Слой обучения придержал эти тревоги: BE их не увидит. quiet — в этом кадре не ушло ни одной другой,
        значит, пауза repeat_s после «тревоги» начинаться не должна."""

    def set_zones(self, zones: list) -> None:
        """Новые зоны камеры на ходу (из BE). Изменились — состояние правила начинается заново."""
        new = {z.zone_id: z for z in zones if z.active and z.camera_id == self.camera_id}
        if new != self.zones:
            self.zones = new
            self.reset()

    def reset(self) -> None:
        """Камера переподключилась: старые track_id недействительны, состояние сбросить."""
