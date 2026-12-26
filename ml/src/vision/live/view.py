"""Что показать поверх видео: кадр конвейера -> компактный JSON. Картинок и векторов здесь нет.

Подписи моделей и состояний живут тут, а не во фронте: новое правило появится в интерфейсе само,
без правки фронта (нет в TITLES — покажем его incident_type).
"""
from __future__ import annotations

import time

TITLES = {
    "zone_intrusion": ("Вход в зону", "Человек зашёл в запретную зону"),
    "fire": ("Пожар", "Открытый огонь в кадре"),
    "fight": ("Драка", "Подозрение, затем подтверждение второй моделью"),
    "fall": ("Падение", "Человек упал и не встаёт"),
    "smoke": ("Дым", "Задымление в кадре"),
    "lying_motionless": ("Лежит без движения", "Долго лежит и не двигается"),
    "camera_tampering": ("Порча камеры", "Камеру закрыли, засветили или повернули"),
    "running": ("Бег", "Человек бежит"),
    "loitering": ("Задержался в зоне", "Слишком долго стоит в зоне"),
    "crowding": ("Скопление людей", "В зоне слишком много людей"),
    "line_crossing": ("Пересечение линии", "Человек пересёк линию"),
    "abandoned_object": ("Оставленный предмет", "Вещь оставили без присмотра"),
    "object_taken": ("Кража вещи", "Чужую вещь унесли"),
    "scene_change": ("Изменение обстановки", "Предмет в зоне пропал или сдвинут"),
}
WARN, ALARM = "warn", "alarm"
STATES = {                                      # (модель, фаза правила) -> подпись, важность
    ("fight", "suspicion"): ("Похоже на драку", WARN),
    ("fight", "confirmation"): ("Драка", ALARM),
    ("fall", "falling"): ("Падает", WARN),
    ("fall", "on_ground"): ("На полу", WARN),
    ("fall", "lying"): ("Лежит", WARN),
    ("fall", "alerted"): ("Падение", ALARM),
    ("zone_intrusion", "inside"): ("В запретной зоне", ALARM),
    ("lying_motionless", "lying"): ("Лежит", WARN),
    ("object_taken", "taken"): ("Кража вещи", ALARM),
}
MAYBE = {"fire": "Похоже на огонь", "smoke": "Похоже на дым"}    # правило ещё не подтвердило
CALM = {"upright"}                              # фазы, которые подписывать не нужно
FIRE_KEEP_S = 0.8                               # огонь ищут 3 раза в секунду: рамку держим до следующего поиска
FIRE_SURE_S = 5.0                               # пожар подтверждён, а модель его на время потеряла: рамка не мигает


def title(model: str) -> tuple[str, str]:
    return TITLES.get(model, (model, ""))


def people(out) -> list[dict]:
    w, h = out.ctx_size
    found, poses, seen = [], dict(out.poses or {}), {t.track_id for t in out.tracks}
    tracks = list(out.tracks)
    for r in out.rules:                         # лежащие, которых нашёл поиск правила, а не общий детектор
        for t, pose in r.found_people() if hasattr(r, "found_people") else ():
            if t.track_id not in seen:
                seen.add(t.track_id)
                tracks.append(t)
                poses[t.track_id] = pose
    for t in tracks:
        states = []
        for r in out.rules:
            phase = r.phase_of(t.track_id) if hasattr(r, "phase_of") else None
            if phase and phase not in CALM:
                text, level = STATES.get((r.incident_type, phase), (title(r.incident_type)[0], WARN))
                states.append({"model": r.incident_type, "text": text, "level": level})
        p = {"id": int(t.track_id), "box": _box(t.bbox, w, h), "conf": round(float(t.conf), 2), "states": states}
        pose = poses.get(t.track_id)
        if pose is not None:
            p["pose"] = [[round(float(x) / w, 4), round(float(y) / h, 4), round(float(c), 2)] for x, y, c in pose]
        found.append(p)
    return found


def fires(out) -> list[dict]:
    """Рамки огня и дыма, которые засчитывает включённое правило: те же классы и порог."""
    w, h = out.ctx_size
    names, found = out.fire_names or {}, []
    for x1, y1, x2, y2, conf, cls in ([] if out.fire is None else out.fire):
        name = names.get(int(cls), str(int(cls)))
        for r in out.rules:
            if "fire" in r.requires and name in getattr(r, "classes", ()) and conf >= getattr(r, "min_conf", 0):
                if hasattr(r, "on_person") and r.on_person((x1, y1, x2, y2), out.tracks):
                    continue
                box = _box((x1, y1, x2, y2), w, h)
                sure = bool(r.confirmed(box)) if hasattr(r, "confirmed") else False
                text = title(r.incident_type)[0] if sure else MAYBE.get(r.incident_type, title(r.incident_type)[0])
                found.append({"model": r.incident_type, "text": text, "box": box,
                              "conf": round(float(conf), 2), "sure": sure})
                break
    return found


def places(out) -> list[dict]:
    """Место, откуда унесли вещь. Идёт в том же списке, что огонь: фронт рисует его рамкой с подписью модели.
    conf пустой: уверенность события — это насколько узнали вещь и человека, а не насколько это кража."""
    return [{"model": r.incident_type, "text": title(r.incident_type)[0], "box": [round(float(v), 4) for v in box],
             "conf": None, "sure": True, "seen_ms": 0}
            for r in out.rules if hasattr(r, "places") for box in r.places()]


def _box(b, w, h) -> list[float]:
    return [round(min(max(float(v) / s, 0.0), 1.0), 4) for v, s in zip(b, (w, h, w, h))]


def _touch(a, b) -> bool:
    """Рамки задевают друг друга: пламя меняет форму, это тот же огонь — старую рамку заменяет новая."""
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


class FrameView:
    """Помнит последние рамки огня камеры; остальное берёт из кадра."""

    def __init__(self):
        self._fire: dict[str, tuple[int, list[tuple]]] = {}    # камера -> (сессия, [(когда видели, рамка)])

    def build(self, out) -> dict:
        now = time.monotonic()
        return {"t": "frame", "session": out.frame.session, "lag_ms": round((now - out.frame.t_read) * 1000),
                "people": people(out), "fires": self._fires(out) + places(out)}

    def _fires(self, out) -> list[dict]:
        """Рамка живёт до следующего поиска, подтверждённый пожар — FIRE_SURE_S; seen_ms — сколько его уже не видно."""
        ts, cid, on = out.frame.ts, out.frame.camera_id, {r.incident_type for r in out.rules}
        session, old = self._fire.get(cid, (None, []))
        kept = old if session == out.frame.session else []
        if out.fire is not None:
            fresh = fires(out)
            kept = [(at, f) for at, f in kept
                    if not any(n["model"] == f["model"] and _touch(n["box"], f["box"]) for n in fresh)]
            kept += [(ts, f) for f in fresh]
        kept = [(at, f) for at, f in kept
                if f["model"] in on and 0 <= (ts - at).total_seconds() <= (FIRE_SURE_S if f["sure"] else FIRE_KEEP_S)]
        self._fire[cid] = out.frame.session, kept
        return [{**f, "seen_ms": round((ts - at).total_seconds() * 1000)} for at, f in kept]
