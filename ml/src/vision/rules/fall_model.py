"""M4: падение по обученной модели скелета одного трека + та же проверка «лежит неподвижно» (ТЗ 6.3).

Правило 1.1 (fall.py) решает «упал» порогами торса и рамки — сверху-в-угол лежащий вдоль взгляда камеры
выглядит узкой рамкой, и правило его пропускает (FALL_M4.md). Здесь «упал» решает модель:

  окно 2 с одного трека (16 шагов) -> FallNet -> вероятности [обычное, падает, на полу]

  UPRIGHT   -> ON_GROUND  P(падает) >= fall_thr
  ON_GROUND               P(падает) + P(на полу) >= ground_thr и неподвижен still_s -> событие fall (одно)
  ON_GROUND -> UPRIGHT    P(падает) + P(на полу) < ground_thr дольше get_up_s — встал, события нет

Неподвижность — как в fall.py: среднее смещение видимых точек (или центра рамки без скелета) < still_motion
размера человека за кадр. Лёг сам (на диван, лавку) — «на полу» без «падает» — события нет.

FALL_V5 (19.12; по умолчанию выключено — поведение v3 то же):
  repair: true   не терять лежащего: оборвавшийся трек продолжает поиск с поворотами кадра (fall_track.py)
  down_s: 3      событие, если за down_s после падения человек НЕ ВСТАЛ (хотя бы 70% кадров «на полу»), даже если
                 шевелится; неподвижность still_s остаётся быстрым путём
  vanish_s: 4    упал и пропал из виду (за партой): не увидели вставшим за vanish_s — событие, уверенность × 0.7
  swap_guard: true  трек перескочил на другого человека -> кандидата сбрасываем и window_s не начинаем новый: в окне
                 модели смешаны двое. Перескок: рамка за кадр ушла дальше 0.6 роста без перекрытия (~8 м/с) или
                 ушла с места, которое в этот же кадр занимает другой трек

Признаки окна (window_features) — одна функция и для обучения (training/fall/train_model.py), и для работы.
Веса: файл torch с {"state_dicts": [...5 фолдов], "config": {...}}; модели фолдов усредняются.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from vision.inference.pose import iou
from vision.rules.base import Detection, Participant, Rule, RuleContext, register
from vision.rules.fall_track import LyingFinder, TrackRepair

ROOT = Path(__file__).resolve().parents[3]
WINDOW_S, STEPS = 2.0, 16
N_KPT = 17
FEAT = 2 + 5 + N_KPT * 3                    # присутствие, скелет; рамка 5; точки x, y, conf
CLASSES = ("other", "falling", "ground")
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
UPRIGHT, ON_GROUND = "upright", "on_ground"


# ---------------- признаки ----------------

def window_features(samples, now_s: float, window_s: float = WINDOW_S, steps: int = STEPS) -> np.ndarray:
    """samples: [(t_s, bbox xyxy, kpts (17,3) | None)] по возрастанию t. -> (steps, FEAT) float32.

    Шаг k = время now − window_s + (k+1)·dt; берётся ближайший кадр в пределах dt/2, иначе «не виден».
    Координаты — относительно первой видимой рамки окна (центр, высота), поэтому не зависят ни от
    разрешения, ни от места человека в кадре.
    """
    x = np.zeros((steps, FEAT), np.float32)
    dt = window_s / steps
    ts = np.asarray([s[0] for s in samples], np.float64)
    picked = []
    for k in range(steps):
        g = now_s - window_s + (k + 1) * dt
        if len(ts):
            j = int(np.argmin(np.abs(ts - g)))
            picked.append(samples[j] if abs(ts[j] - g) <= dt / 2 + 1e-6 else None)
        else:
            picked.append(None)
    ref = next((p for p in picked if p is not None), None)
    if ref is None:
        return x
    rb = ref[1]
    rcx, rcy, rh = (rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2, max(rb[3] - rb[1], 1e-3)
    for k, p in enumerate(picked):
        if p is None:
            continue
        b, kp = p[1], p[2]
        w, h = max(b[2] - b[0], 1e-3), max(b[3] - b[1], 1e-3)
        x[k, 0] = 1.0
        x[k, 2:7] = ((b[0] + b[2]) / 2 - rcx) / rh, ((b[1] + b[3]) / 2 - rcy) / rh, w / rh, h / rh, np.log(w / h)
        if kp is not None:
            x[k, 1] = 1.0
            kp = np.asarray(kp, np.float32)
            x[k, 7::3] = (kp[:, 0] - rcx) / rh
            x[k, 8::3] = (kp[:, 1] - rcy) / rh
            x[k, 9::3] = kp[:, 2]
    return x


def flip_x(x: np.ndarray) -> np.ndarray:
    """Зеркало по горизонтали (аугментация): x → −x, левые и правые точки меняются местами."""
    y = x.copy()
    y[..., 2] *= -1
    y[..., 7::3] *= -1
    kp = y[..., 7:].reshape(*y.shape[:-1], N_KPT, 3).copy()
    for a, b in FLIP_PAIRS:
        kp[..., [a, b], :] = kp[..., [b, a], :]
    y[..., 7:] = kp.reshape(*y.shape[:-1], N_KPT * 3)
    return y


# ---------------- модель ----------------

def make_net(hidden: int = 64):
    import torch.nn as nn

    class FallNet(nn.Module):
        """GRU по 16 шагам окна -> 3 класса (обычное / падает / на полу)."""

        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(FEAT, hidden), nn.ReLU())
            self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * hidden, len(CLASSES)))

        def forward(self, x):                      # (B, T, FEAT)
            h, _ = self.gru(self.inp(x))
            return self.head(h.mean(1))
    return FallNet()


class FallScorer:
    """Ансамбль моделей фолдов: среднее softmax."""

    def __init__(self, weights: str, device: str = "cpu"):
        import torch

        path = Path(weights)
        if not path.is_absolute():
            path = ROOT / path
        ck = torch.load(path, map_location=device, weights_only=False)
        self.config = ck.get("config", {})
        self.models = []
        for sd in ck["state_dicts"]:
            m = make_net(self.config.get("hidden", 64)).to(device).eval()
            m.load_state_dict(sd)
            self.models.append(m)
        self.device, self._torch = device, torch

    def __call__(self, x: np.ndarray) -> np.ndarray:       # (n, T, FEAT) -> (n, 3)
        if not len(x):
            return np.zeros((0, len(CLASSES)), np.float32)
        t = self._torch
        with t.no_grad():
            xb = t.from_numpy(np.ascontiguousarray(x, np.float32)).to(self.device)
            p = sum(t.softmax(m(xb), 1) for m in self.models) / len(self.models)
        return p.cpu().numpy()


# ---------------- правило ----------------

@dataclass
class _State:
    samples: deque = field(default_factory=deque)       # (t_s, bbox, kpts | None)
    phase: str = UPRIGHT
    still_since: float | None = None
    upright_since: float | None = None
    prev_kpts: np.ndarray | None = None
    prev_center: tuple[float, float] | None = None
    p_fall: float = 0.0
    alerted: bool = False
    last_seen: float = 0.0
    fall_t: float = 0.0              # когда модель узнала падение
    n_after: int = 0                 # кадров с тех пор и сколько из них «на полу»
    n_down: int = 0
    last_down: bool = False
    prev_box: tuple | None = None
    prev_t: float = 0.0
    swap_t: float | None = None      # когда трек перескочил на другого человека
    track: object = None             # последний вид трека — участник события, если человек пропал


@register("fall_model")
class FallModelRule(Rule):
    incident_type = "fall"
    requires = {"persons", "poses"}

    def __init__(self, camera_id: str, params: dict):
        super().__init__(camera_id, params)
        p = params
        self.fall_thr = float(p.get("fall_thr", 0.5))
        self.ground_thr = float(p.get("ground_thr", 0.5))
        self.still_s = float(p.get("still_s", 3.0))
        self.still_motion = float(p.get("still_motion", 0.05))
        self.get_up_s = float(p.get("get_up_s", 0.5))
        self.kpt_conf = float(p.get("kpt_conf", 0.5))
        self.forget_s = float(p.get("forget_s", 10.0))
        self.down_s = float(p["down_s"]) if p.get("down_s") else None
        self.down_share = float(p.get("down_share", 0.7))
        self.vanish_s = float(p["vanish_s"]) if p.get("vanish_s") else None
        self.swap_guard = bool(p.get("swap_guard", False))
        self.repair = TrackRepair(LyingFinder(**(p.get("finder") or {}))) if p.get("repair") else None
        self.scorer = FallScorer(p["weights"], p.get("device", "cpu")) if p.get("weights") else None
        cfg = self.scorer.config if self.scorer else {}
        self.window_s = float(cfg.get("window_s", WINDOW_S))
        self.steps = int(cfg.get("steps", STEPS))
        self._state: dict[int, _State] = {}
        self._t0: datetime | None = None

    def reset(self) -> None:
        self._state.clear()
        self._t0 = None
        if self.repair:
            self.repair.reset()

    def observe(self, ctx: RuleContext) -> tuple[float, list, np.ndarray]:
        """Обновить окна треков кадром -> (t_s, треки, признаки (n, T, FEAT)). Обучение зовёт только это."""
        self._t0 = self._t0 or ctx.ts
        now = (ctx.ts - self._t0).total_seconds()
        poses = ctx.poses or {}
        feats = []
        for t in ctx.tracks:
            st = self._state.setdefault(t.track_id, _State())
            st.last_seen = now
            kp = poses.get(t.track_id)
            st.samples.append((now, tuple(t.bbox), None if kp is None else np.asarray(kp, np.float32)))
            while st.samples and now - st.samples[0][0] > self.window_s + 0.5:
                st.samples.popleft()
            feats.append(window_features(st.samples, now, self.window_s, self.steps))
        x = np.stack(feats) if feats else np.zeros((0, self.steps, FEAT), np.float32)
        return now, list(ctx.tracks), x

    def probs(self, ctx: RuleContext, x: np.ndarray) -> np.ndarray:
        if self.scorer is None:
            raise RuntimeError("fall_model: не заданы weights")
        return self.scorer(x)

    def update(self, ctx: RuleContext) -> list[Detection]:
        if self.repair:
            ctx = self._repaired(ctx)
        now, tracks, x = self.observe(ctx)
        probs = self.probs(ctx, x)
        poses = ctx.poses or {}
        out = []
        for t, p in zip(tracks, probs):
            st = self._state[t.track_id]
            kpts = poses.get(t.track_id)
            down = float(p[1] + p[2]) >= self.ground_thr
            if self.swap_guard and self._swapped(st, t, tracks, now):
                st.swap_t, st.phase, st.alerted = now, UPRIGHT, False
            st.prev_box, st.prev_t = t.bbox, now
            mixed = st.swap_t is not None and now - st.swap_t < self.window_s
            if st.phase == UPRIGHT:
                if p[1] >= self.fall_thr and not mixed:
                    st.phase, st.still_since, st.upright_since, st.p_fall = ON_GROUND, now, None, float(p[1])
                    st.fall_t, st.n_after, st.n_down = now, 0, 0
            else:
                st.p_fall = max(st.p_fall, float(p[1]))
                st.n_after += 1
                st.n_down += int(down)
                if not down:
                    st.upright_since = st.upright_since if st.upright_since is not None else now
                    if now - st.upright_since >= self.get_up_s:
                        st.phase, st.alerted = UPRIGHT, False          # встал — события нет
                else:
                    st.upright_since = None
                    m = self._motion(st, kpts, t.bbox)
                    if m is not None and m > self.still_motion:
                        st.still_since = now
                    still = st.still_since is not None and now - st.still_since >= self.still_s
                    not_up = (self.down_s is not None and now - st.fall_t >= self.down_s
                              and st.n_down >= self.down_share * st.n_after)
                    if not st.alerted and (still or not_up):
                        st.alerted = True
                        out.append(self._event(ctx, t, min(float(t.conf), st.p_fall)))
            st.last_down, st.track = down, t
            st.prev_kpts = kpts
            st.prev_center = ((t.bbox[0] + t.bbox[2]) / 2, (t.bbox[1] + t.bbox[3]) / 2)
        if self.vanish_s is not None:
            for st in self._state.values():
                if (st.phase == ON_GROUND and not st.alerted and st.last_down and now - st.last_seen >= 0.5
                        and now - st.fall_t >= self.vanish_s):
                    st.alerted = True
                    out.append(self._event(ctx, st.track, 0.7 * min(float(st.track.conf), st.p_fall)))
        for tid, st in list(self._state.items()):
            if now - st.last_seen > self.forget_s:
                del self._state[tid]
        return out

    def _event(self, ctx: RuleContext, t, conf: float) -> Detection:
        return Detection(incident_type=self.incident_type, event_type="detection", camera_id=self.camera_id,
                         occurred_at=ctx.ts, confidence=round(conf, 3),
                         participants=[Participant(t.track_id, ctx.norm_bbox(t.bbox), round(float(t.conf), 3))])

    def _repaired(self, ctx: RuleContext) -> RuleContext:
        self._t0 = self._t0 or ctx.ts
        got = self.repair.update((ctx.ts - self._t0).total_seconds(), ctx.tracks, ctx.poses or {}, ctx.image)
        return replace(ctx, tracks=[t for t, _, _ in got], poses={t.track_id: k for t, k, _ in got if k is not None})

    @staticmethod
    def _swapped(st: _State, t, tracks, now: float) -> bool:
        a, b = st.prev_box, t.bbox
        if a is None or now - st.prev_t > 0.3:             # после перерыва большой сдвиг — обычное дело
            return False
        same = iou(a, b)
        size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 1e-6)
        step = float(np.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3])) / 2 / size
        if step > 0.6 and same < 0.15:
            return True
        return same < 0.5 and any(o.track_id != t.track_id and iou(a, o.bbox) >= 0.7 for o in tracks)

    def _motion(self, st: _State, cur, bbox) -> float | None:
        """Смещение за кадр в долях размера человека: по точкам, без скелета — по центру рамки."""
        size = max(bbox[2] - bbox[0], bbox[3] - bbox[1], 1e-6)
        if st.prev_kpts is not None and cur is not None:
            prev, cur = np.asarray(st.prev_kpts), np.asarray(cur)
            vis = (prev[:, 2] > self.kpt_conf) & (cur[:, 2] > self.kpt_conf)
            if vis.sum() >= 3:
                return float(np.linalg.norm(cur[vis, :2] - prev[vis, :2], axis=1).mean() / size)
        if st.prev_center is None:
            return None
        cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        return float(np.hypot(cx - st.prev_center[0], cy - st.prev_center[1]) / size)
