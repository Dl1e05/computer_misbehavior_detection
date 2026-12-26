"""Можно ли сейчас верить картинке камеры — для правил предметов (само не правило, событий не даёт).

Камеру закрыли, засветили, расфокусировали или повернули — вещи пропадают из рамок все разом, и правило приняло бы это за
кражу. Проверка та же, что у camera_tampering, с двумя отличиями: без выдержки hold_s (сомнение — сразу пауза) и только по
доле потерянных блоков: общие признаки кадра (контраст, контуры) на однотонном фоне меняет и один человек у стола.
check(ctx) на каждом кадре, где искали предметы:
- OK      — картинка обычная, эталон сцены ещё не выучен или в сцене мало рисунка (судить не по чему);
- PAUSE   — картинка испорчена или ещё не продержалась нормальной settle_s: вещи не трогаем, ничего не решаем;
- RESUME  — снова видно ту же сцену: вещи на местах сверяем заново;
- RELEARN — камеру так и оставили в новом положении: прежние места не годятся, начинаем с нуля.
Испорчено дольше give_up_s — тоже RELEARN: иначе устаревший эталон (солнце, перестановка) молча выключил бы правило.
Цена: кражу, пока камера закрыта, эти правила могут не увидеть — для неё есть сигнал camera_tampering.
"""
from __future__ import annotations

from datetime import datetime

from vision.rules.tampering import CameraTamperingRule

OK, PAUSE, RESUME, RELEARN = "ok", "pause", "resume", "relearn"


class _Scene(CameraTamperingRule):
    def classify(self, m, gray=None):
        kind, strength = super().classify(m, gray)
        if kind in (None, "glare"):
            return kind, strength
        lost = self._lost(gray)
        if lost is None or (kind != "defocused" and lost < self.min_lost):
            return None, 0.0
        return kind, strength


class SceneGuard:
    def __init__(self, camera_id: str, params: dict | None = None):
        p = dict(params or {})
        self.settle_s = float(p.pop("settle_s", 2.0))
        self.give_up_s = float(p.pop("give_up_s", 300.0))
        # check_hz: предметы ищут 2 раза в секунду, проверяем каждый такой кадр
        self.scene = _Scene(camera_id, {"min_lost": 0.5, "min_blocks": 12, "dark_ok": True, **p, "check_hz": 1000})
        self.checks = self.paused = 0                            # сколько кадров проверено и сколько из них на паузе
        self.reset()

    def reset(self) -> None:
        self.scene.reset()
        self.bad_since: datetime | None = None
        self.good_since: datetime | None = None

    def check(self, ctx) -> str:
        state = self._check(ctx)
        self.checks += 1
        self.paused += state == PAUSE
        return state

    def _check(self, ctx) -> str:
        if ctx.image is None:
            return OK
        ref = self.scene.ref_gray
        self.scene.update(ctx)
        now = ctx.ts
        if self.scene.state not in ("learning", "normal"):
            self.bad_since, self.good_since = self.bad_since or now, None
            turned = self.scene.ref_gray is not ref                  # новый вид камеры принят за норму
            if turned or (now - self.bad_since).total_seconds() >= self.give_up_s:
                self.reset()
                return RELEARN
            return PAUSE
        if self.bad_since is None:
            return OK
        self.good_since = self.good_since or now
        if (now - self.good_since).total_seconds() < self.settle_s:
            return PAUSE
        self.bad_since = self.good_since = None
        return RESUME
