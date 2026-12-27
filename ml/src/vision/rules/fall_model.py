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
  repair: true   не терять лежащего: оборвавшийся трек продолжает поиск с поворотами кадра (fall_track.py);
                 search_delay: true — искать в фоне, находка на кадр позже (для перегруженного узла)
  down_s: 3      событие, если за down_s после падения человек НЕ ВСТАЛ (хотя бы 70% кадров «на полу»), даже если
                 шевелится; неподвижность still_s остаётся быстрым путём
  vanish_s: 4    упал и пропал из виду (за партой): не увидели вставшим за vanish_s — событие, уверенность × 0.7
  swap_guard: true  трек перескочил на другого человека -> кандидата сбрасываем и window_s не начинаем новый: в окне
                 модели смешаны двое. Перескок: рамка за кадр ушла дальше 0.6 роста без перекрытия (~8 м/с) или
                 ушла с места, которое в этот же кадр занимает другой трек
FALL_V6, раздел 7 (20.12; НЕ приняты: ложные на сидящих. По умолчанию выключены — v5 не меняется):
  need_low: 0.5  в этой доле кадров после падения поза должна быть низкой (_is_low): стоящему — никогда
  hold_iou: 0.6  «встал» — это движение: пока рамка лежащего почти та же, что была при P(на полу) >= ground_thr, он лежит
                 (через 2 с неподвижности в окне модели не остаётся самого падения, и она сомневается)
  recall_s: 3    падение узнано, сомнение сбросило кандидата, но за recall_s человек всё-таки на полу — продолжаем
  carry_s: 3     то же для нового трека на месте пропавшего упавшего: номер сменился, человек тот же
FALL_FLOOR (25.12; по умолчанию выключено):
  floor: {after_s: 5}  коридоры: лежит на полу after_s — событие lying_motionless, даже если падения не видели (rules/floor.py)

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
from vision.rules.base import Detection, Learn, Participant, Rule, RuleContext, register
from vision.rules.fall_track import LyingFinder, SharedBatch, TrackRepair
from vision.rules.floor import INCIDENT as LYING, FloorWatch

ROOT = Path(__file__).resolve().parents[3]
WINDOW_S, STEPS = 2.0, 16
N_KPT = 17
FEAT = 2 + 5 + N_KPT * 3                    # присутствие, скелет; рамка 5; точки x, y, conf
CLASSES = ("other", "falling", "ground")
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
UPRIGHT, ON_GROUND = "upright", "on_ground"
SHOW_FOUND_S = 1.0                          # эфир: лежащего ищут раз в 0.25 с и не всегда находят — рамку держим между поисками


# ---------------- признаки ----------------

def window_features(samples, now_s: float, window_s: float = WINDOW_S, steps: int = STEPS) -> np.ndarray:
    """samples: [(t_s, bbox xyxy, kpts (17,3) | None)] по возрастанию t. -> (steps, FEAT) float32.

    Шаг k = время now − window_s + (k+1)·dt; берётся ближайший кадр в пределах dt/2, иначе «не виден».
    Координаты — относительно первой видимой рамки окна (центр, высота), поэтому не зависят ни от
    разрешения, ни от места человека в кадре.
    """
    x = np.zeros((steps, FEAT), np.float32)
    if not len(samples):
        return x
    samples = list(samples)
    dt = window_s / steps
    gap = np.abs(np.asarray([s[0] for s in samples], np.float64)[None] - (now_s - window_s + np.arange(1, steps + 1) * dt)[:, None])
    near = gap.argmin(1)
    seen = np.flatnonzero(gap[np.arange(steps), near] <= dt / 2 + 1e-6)      # шаги окна, где человек виден
    if not len(seen):
        return x
    near = near[seen]
    b = np.asarray([samples[j][1] for j in near], np.float64)
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    w, h = np.maximum(b[:, 2] - b[:, 0], 1e-3), np.maximum(b[:, 3] - b[:, 1], 1e-3)
    rcx, rcy, rh = cx[0], cy[0], h[0]
    x[seen, 0] = 1.0
    x[seen, 2:7] = np.stack([(cx - rcx) / rh, (cy - rcy) / rh, w / rh, h / rh, np.log(w / h)], 1)
    posed = [(k, samples[j][2]) for k, j in zip(seen, near) if samples[j][2] is not None]
    if posed:
        ks = [k for k, _ in posed]
        kp = np.asarray([p for _, p in posed], np.float64)
        kp[..., 0] = (kp[..., 0] - rcx) / rh
        kp[..., 1] = (kp[..., 1] - rcy) / rh
        x[ks, 1] = 1.0
        x[ks, 7:] = kp.reshape(len(ks), -1)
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


class _Ensemble:
    """GRU всех фолдов и обоих направлений одной пачкой: то же, что FallNet по очереди, но на CPU в 2–5 раз быстрее."""

    def __init__(self, state_dicts, device: str = "cpu"):
        import torch

        def w(name):                                                       # (фолд, вход, выход)
            return torch.stack([sd[name].float() for sd in state_dicts]).transpose(1, 2).contiguous().to(device)

        def b(name):                                                       # (фолд, 1, выход)
            return torch.stack([sd[name].float() for sd in state_dicts])[:, None].to(device)

        def both(f, name):                                                 # вперёд и назад — одной пачкой
            return torch.cat([f(name), f(name + "_reverse")])
        self._torch, self.device = torch, device
        self.inp = b("inp.0.bias"), w("inp.0.weight")
        self.head = b("head.1.bias"), w("head.1.weight")
        self.wx = both(b, "gru.bias_ih_l0"), both(w, "gru.weight_ih_l0")
        self.wh = both(b, "gru.bias_hh_l0"), both(w, "gru.weight_hh_l0")

    def __call__(self, x: np.ndarray, hidden: bool = False) -> np.ndarray:  # (n, T, FEAT) -> (n, 3)
        """hidden — вместо ответа признаки перед последним слоем всех фолдов: (n, фолдов * 2 * hid)."""
        t = self._torch
        with t.inference_mode():
            xb = t.from_numpy(np.ascontiguousarray(x, np.float32)).to(self.device)
            n, steps, feat = xb.shape
            k = len(self.inp[1])
            v = t.relu(t.baddbmm(self.inp[0], xb.reshape(1, n * steps, feat).expand(k, -1, -1), self.inp[1]))
            hid = v.shape[2]
            v = v.view(k, n, steps, hid)
            v = t.cat([v, v.flip(2)]).view(2 * k, n * steps, hid)
            h = t.zeros(2 * k, n, hid, device=xb.device)
            acc = t.zeros_like(h)
            for a in t.baddbmm(self.wx[0], v, self.wx[1]).view(2 * k, n, steps, 3 * hid).unbind(2):
                c = t.baddbmm(self.wh[0], h, self.wh[1])
                g = t.sigmoid(a[..., :2 * hid] + c[..., :2 * hid])         # reset, update
                h = t.lerp(t.tanh(a[..., 2 * hid:] + g[..., :hid] * c[..., 2 * hid:]), h, g[..., hid:])
                acc += h
            mean = t.cat([acc[:k], acc[k:]], 2) / steps
            if hidden:
                return mean.transpose(0, 1).reshape(n, -1).cpu().numpy()
            y = t.baddbmm(self.head[0], mean, self.head[1])
            return t.softmax(y, 2).mean(0).cpu().numpy()


class FallScorer:
    """Ансамбль моделей фолдов: среднее softmax."""

    _loaded: dict = {}

    @classmethod
    def shared(cls, weights: str, device: str = "cpu") -> "FallScorer":
        """Один на процесс: только так окна разных камер попадают в одну пачку (ask)."""
        path = Path(weights)
        key = (str(path if path.is_absolute() else ROOT / path), str(device))
        if key not in cls._loaded:
            cls._loaded[key] = cls(weights, device)
        return cls._loaded[key]

    def __init__(self, weights: str, device: str = "cpu"):
        import torch

        path = Path(weights)
        if not path.is_absolute():
            path = ROOT / path
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.config, self.space = ck.get("config", {}), path.stem
        self.net = _Ensemble(ck["state_dicts"], device)
        self.batch = SharedBatch(self.net)

    def __call__(self, x: np.ndarray) -> np.ndarray:       # (n, T, FEAT) -> (n, 3)
        return self.net(x) if len(x) else np.zeros((0, len(CLASSES)), np.float32)

    def learn(self, fell: np.ndarray, now: np.ndarray) -> Learn:
        """Признаки тревоги для vision/feedback: окно в миг падения и окно в миг тревоги."""
        raw = np.stack([fell, now])
        return Learn(self.space, self.net(raw, hidden=True).reshape(-1), raw)

    def ask(self, x: np.ndarray):
        """То же одной пачкой на все камеры -> заявка, ответ — result()."""
        return self.batch.add(x)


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
    born: float | None = None
    fall_t: float = 0.0              # когда модель узнала падение
    n_after: int = 0                 # кадров с тех пор и сколько из них «на полу»
    n_down: int = 0
    n_low: int = 0                   # сколько из них поза «низкая» (_is_low)
    last_down: bool = False
    prev_box: tuple | None = None
    prev_t: float = 0.0
    swap_t: float | None = None      # когда трек перескочил на другого человека
    track: object = None             # последний вид трека — участник события, если человек пропал
    down_box: tuple | None = None    # рамка, когда модель последний раз уверенно (ground_s подряд) сказала «на полу»
    ground_since: float | None = None
    low: bool = True
    stand_h: float = 0.0             # рост рамки до падения
    heights: deque = field(default_factory=deque)       # (t_s, высота рамки) за последние 3 с
    fell_t: float = -1e9             # последний раз P(падает) >= fall_thr, и с какой уверенностью
    fell_p: float = 0.0
    fell_x: np.ndarray | None = None # окно модели в миг fall_t
    held_t: float | None = None      # слой обучения придержал тревогу
    lying: bool = False              # только для эфира: уверенно на полу и поза лежачая, даже если падения не видели


@dataclass
class _Ahead:
    """Что prepare уже сделал для кадра ctx."""
    ctx: RuleContext
    seen: tuple | None = None        # (ctx с продолженными треками, now, треки, признаки) — после этапа 1
    job: object = None               # заявка в GRU
    error: Exception | None = None   # бросит update: сбой одной камеры не срывает подготовку остальных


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
        self.hold_iou = float(p.get("hold_iou") or 0.0)
        self.ground_s = float(p.get("ground_s", 0.5))
        self.need_low = float(p.get("need_low") or 0.0)
        self.low_ratio, self.low_angle = float(p.get("low_ratio", 0.8)), float(p.get("low_angle", 45.0))
        self.recall_s, self.carry_s = float(p.get("recall_s") or 0.0), float(p.get("carry_s") or 0.0)
        self.repair = TrackRepair(LyingFinder(**(p.get("finder") or {})),
                                  delay=bool(p.get("search_delay", False))) if p.get("repair") else None
        self.scorer = FallScorer.shared(p["weights"], p.get("device", "cpu")) if p.get("weights") else None
        # repeat_s > 0 (21.12): после тревоги на камере repeat_s секунд новые падения на ней не шлём (демо-ролик по
        # кругу даёт «новое» падение каждый круг). Цена — второе падение на той же камере в эти секунды не придёт.
        self.repeat_s = float(p.get("repeat_s", 0.0))
        self.held_max_s = float(p.get("held_max_s", 15.0))   # придержали, а человек всё лежит — тревога уходит всё равно
        self._alarm_before: datetime | None = None
        self._last_alarm: datetime | None = None   # reset() не сбрасывает: переподключение — не повод для тревоги
        self.floor = FloorWatch(p["floor"]) if p.get("floor") else None
        self._fall_sent: set[int] = set()          # о падении этих людей сообщили, и они ещё не встали
        cfg = self.scorer.config if self.scorer else {}
        self.window_s = float(cfg.get("window_s", WINDOW_S))
        self.steps = int(cfg.get("steps", STEPS))
        self._state: dict[int, _State] = {}
        self._t0: datetime | None = None
        self._ahead: _Ahead | None = None
        self._job = None                           # заявка в GRU для probs текущего update
        self._found: dict[int, tuple] = {}         # для эфира: id -> (когда, трек, скелет) найденных поиском
        self._live: tuple[float, list] = (0.0, [])  # время и рамки обычных треков последнего кадра

    def reset(self) -> None:
        self._state.clear()
        self._t0 = self._ahead = self._job = None  # заявки без хозяина из общих пачек пропадают сами
        self._found, self._live = {}, (0.0, [])
        if self.repair:
            self.repair.reset()
        if self.floor:
            self.floor.reset()
            self._fall_sent.clear()

    def phase_of(self, track_id: int) -> str | None:
        """Для отрисовки: upright / lying (лежит, падения не засчитано) / on_ground / alerted (падение засчитано)."""
        st = self._state.get(self.repair.alias.get(track_id, track_id) if self.repair else track_id)
        if st is None:
            return None
        if st.phase == ON_GROUND:
            return "alerted" if st.alerted else ON_GROUND
        return "lying" if st.lying else st.phase

    def found_people(self) -> list[tuple]:
        """Для отрисовки: [(трек, скелет)] лежащих, которых обычный детектор потерял, а поиск нашёл. На тревоги не влияет."""
        now, boxes = self._live
        out = []
        for at, t, k in sorted(self._found.values(), key=lambda f: -f[0]):
            if now - at <= SHOW_FOUND_S and all(iou(t.bbox, b) < 0.4 for b in boxes):
                out.append((t, k))
                boxes = [*boxes, t.bbox]
        return out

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
        job, self._job = self._job, None
        return job.result() if job is not None else self.scorer(x)

    def prepare(self, ctx: RuleContext, stage: int) -> None:
        """0 — разобрать треки и заявить поиск пропавших; 1 — применить находки, обновить окна, заявить GRU."""
        a = self._ahead
        try:
            if stage == 0 and (a is None or a.ctx is not ctx):
                a = self._ahead = _Ahead(ctx)      # прошлый кадр, не доведённый до update, забываем
                if self.repair:
                    self.repair.begin(self._now(ctx), ctx.tracks, ctx.poses or {}, ctx.image)
            elif stage == 1 and a is not None and a.ctx is ctx and a.seen is None and a.error is None:
                full = self._repaired(ctx) if self.repair else ctx
                a.seen = (full, *self.observe(full))
                if len(a.seen[3]) and hasattr(self.scorer, "ask"):
                    a.job = self.scorer.ask(a.seen[3])
        except Exception as err:
            a.error = err

    def update(self, ctx: RuleContext) -> list[Detection]:
        if self._ahead is not None:
            self.prepare(ctx, 1)                   # этап 1 могли не позвать
        a, self._ahead = self._ahead, None
        if a is not None and a.ctx is ctx:
            if a.error is not None:
                raise a.error
            (ctx, now, tracks, x), self._job = a.seen, a.job
        else:
            self._job = None
            if self.repair:
                self.repair.half = None
                ctx = self._repaired(ctx)
            now, tracks, x = self.observe(ctx)
        probs = self.probs(ctx, x)
        poses = ctx.poses or {}
        out, floor = [], []
        for i, (t, p) in enumerate(zip(tracks, probs)):
            st = self._state[t.track_id]
            win = None if x is None else x[i]
            st.born = now if st.born is None else st.born
            kpts = poses.get(t.track_id)
            down = float(p[1] + p[2]) >= self.ground_thr
            if self.swap_guard and self._swapped(st, t, tracks, now):
                st.swap_t, st.phase, st.alerted = now, UPRIGHT, False
                st.down_box, st.fell_t = None, -1e9
                if self.floor:
                    self.floor.forget(t.track_id)
            st.prev_box, st.prev_t = t.bbox, now
            mixed = st.swap_t is not None and now - st.swap_t < self.window_s
            ground = float(p[2]) >= self.ground_thr
            if p[1] >= self.fall_thr and not mixed:
                st.fell_t, st.fell_p = now, float(p[1])
            if self.need_low or self.hold_iou or self.recall_s or self.carry_s:
                st.low = self._is_low(st, kpts, t.bbox, now)
            on_floor = False                                    # уверенно на полу уже ground_s подряд
            if ground and st.low:
                st.ground_since = now if st.ground_since is None else st.ground_since
                on_floor = now - st.ground_since >= self.ground_s
                if on_floor:
                    st.down_box = tuple(t.bbox)
            else:
                st.ground_since = None
                if self.hold_iou and st.phase == ON_GROUND and st.down_box is not None:
                    down = down or iou(st.down_box, t.bbox) >= self.hold_iou
            st.lying = (ground and st.ground_since is not None and now - st.ground_since >= self.ground_s
                        and self._lying_pose(kpts, t.bbox))
            if self.floor:
                floor.append((t, ground and not mixed and self._lying_pose(kpts, t.bbox)))
            if st.phase == UPRIGHT:
                fell = float(p[1]) if p[1] >= self.fall_thr else self._fell_before(st, t, tracks, now) if on_floor else 0.0
                if fell and not mixed:
                    st.phase, st.still_since, st.upright_since, st.p_fall = ON_GROUND, now, None, fell
                    st.fall_t, st.n_after, st.n_down, st.n_low = now, 0, 0, 0
                    st.fell_x, st.held_t = None if win is None else win.copy(), None
                    if p[1] >= self.fall_thr:
                        st.down_box = None                     # якорь — только из этого падения
            else:
                st.p_fall = max(st.p_fall, float(p[1]))
                st.n_after += 1
                st.n_down += int(down)
                st.n_low += int(st.low)
                if not down:
                    st.upright_since = st.upright_since if st.upright_since is not None else now
                    if now - st.upright_since >= self.get_up_s:
                        st.phase, st.alerted, st.down_box = UPRIGHT, False, None      # встал — события нет
                        st.held_t = None
                else:
                    st.upright_since = None
                    m = self._motion(st, kpts, t.bbox)
                    if m is not None and m > self.still_motion:
                        st.still_since = now
                    still = st.still_since is not None and now - st.still_since >= self.still_s
                    not_up = (self.down_s is not None and now - st.fall_t >= self.down_s
                              and st.n_down >= self.down_share * st.n_after)
                    if not st.alerted and (still or not_up) and st.n_low >= self.need_low * st.n_after:
                        st.alerted = True
                        out.append(self._event(ctx, t, min(float(t.conf), st.p_fall), st, win))
                    elif st.held_t is not None and now - st.held_t >= self.held_max_s:
                        st.held_t = None
                        out.append(self._event(ctx, t, min(float(t.conf), st.p_fall), st, win, force=True))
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
        if self.floor:
            out += self._on_floor(ctx, now, floor, out)
        if out and self.repeat_s > 0:
            if self._last_alarm is not None and (ctx.ts - self._last_alarm).total_seconds() <= self.repeat_s:
                return []
            self._alarm_before, self._last_alarm = self._last_alarm, ctx.ts
        return out

    def _on_floor(self, ctx: RuleContext, now: float, people: list, fallen: list[Detection]) -> list[Detection]:
        """Лежащие на полу, о чьём падении ещё не сообщали."""
        self.floor.memory.look(now, ctx.image, [t.bbox for t, _ in people])
        self._fall_sent = {tid for tid in self._fall_sent if tid in self._state and self._state[tid].alerted}
        self._fall_sent |= {q.track_id for d in fallen for q in d.participants}
        for tid in self._fall_sent:
            self.floor.told(tid)
        due = self.floor.step(now, people, ctx.frame_w, ctx.frame_h)
        kind = self.incident_type if self.floor.as_fall else LYING
        return [Detection(incident_type=kind, event_type="detection", camera_id=self.camera_id, occurred_at=ctx.ts,
                          confidence=round(float(t.conf), 3), faces=False, version_of="fall_floor",
                          participants=[Participant(t.track_id, ctx.norm_bbox(t.bbox), round(float(t.conf), 3))])
                for t in due if t.track_id not in self._fall_sent]

    def _is_low(self, st: _State, kpts, bbox, now: float) -> bool:
        """Поза похожа на лежащего: рамка ниже, чем была до падения, или торс отклонён от вертикали. У стоящего — нет."""
        h = bbox[3] - bbox[1]
        st.heights.append((now, h))
        while now - st.heights[0][0] > 3.0:
            st.heights.popleft()
        if st.phase == UPRIGHT or not st.stand_h:
            st.stand_h = max(x for _, x in st.heights)
        return h <= self.low_ratio * st.stand_h or self._lying_pose(kpts, bbox)

    def _lying_pose(self, kpts, bbox) -> bool:
        """Рамка шире своей высоты или торс отклонён от вертикали."""
        if bbox[2] - bbox[0] >= 1.2 * (bbox[3] - bbox[1]):
            return True
        if kpts is None:
            return False
        k = np.asarray(kpts)
        up, dn = k[5:7][k[5:7, 2] > self.kpt_conf, :2], k[11:13][k[11:13, 2] > self.kpt_conf, :2]
        if not len(up) or not len(dn):
            return False
        dx, dy = dn.mean(0) - up.mean(0)
        return float(np.degrees(np.arctan2(abs(dx), dy))) >= self.low_angle

    def _fell_before(self, st: _State, t, tracks, now: float) -> float:
        """Человек на полу, а падение узнано раньше: этим же треком или пропавшим, на чьём месте возник этот."""
        if now - st.fell_t <= self.recall_s:
            return st.fell_p
        if not self.carry_s:
            return 0.0
        seen = {o.track_id for o in tracks}
        for tid, o in self._state.items():
            if tid in seen or o.prev_box is None or now - o.fell_t > self.carry_s or o.alerted or st.born < o.last_seen - 0.3:
                continue
            a, b = o.prev_box, t.bbox
            size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 1e-6)
            if float(np.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3])) / 2 / size <= 0.9:
                o.phase, o.fell_t = UPRIGHT, -1e9              # история перешла к новому треку
                return o.fell_p
        return 0.0

    def on_held(self, dets: list[Detection], quiet: bool) -> None:
        if quiet and self.repeat_s > 0:
            self._last_alarm = self._alarm_before
        for d in dets:
            if d.incident_type != self.incident_type:
                continue
            st = self._state.get(d.participants[0].track_id)
            if st is not None:
                st.held_t = (d.occurred_at - self._t0).total_seconds()

    def _event(self, ctx: RuleContext, t, conf: float, st: _State | None = None, win=None, force: bool = False) -> Detection:
        """st, win — состояние и окно человека: из них признаки для обучения (пропавшего из виду не учим)."""
        learn = None
        if st is not None and st.fell_x is not None and win is not None and hasattr(self.scorer, "learn"):
            learn = self.scorer.learn(st.fell_x, win)
        return Detection(incident_type=self.incident_type, event_type="detection", camera_id=self.camera_id,
                         occurred_at=ctx.ts, confidence=round(conf, 3), learn=learn, force=force,
                         participants=[Participant(t.track_id, ctx.norm_bbox(t.bbox), round(float(t.conf), 3))])

    def _now(self, ctx: RuleContext) -> float:
        self._t0 = self._t0 or ctx.ts
        return (ctx.ts - self._t0).total_seconds()

    def _repaired(self, ctx: RuleContext) -> RuleContext:
        if self.repair.half is not None:           # этот кадр уже начат в prepare(ctx, 0)
            got = self.repair.finish()
        else:
            got = self.repair.update(self._now(ctx), ctx.tracks, ctx.poses or {}, ctx.image)
        now = self._now(ctx)
        self._live = now, [t.bbox for t, _, found in got if not found]
        for t, k, found in got:
            if found:
                self._found[t.track_id] = now, t, k
            else:
                self._found.pop(t.track_id, None)
        self._found = {i: f for i, f in self._found.items() if now - f[0] <= SHOW_FOUND_S}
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
