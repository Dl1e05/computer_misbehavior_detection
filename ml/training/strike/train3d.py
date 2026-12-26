"""STRIKE_V1, рецепт 3: модель удара по 3D-скелетам NTU 60/120 через случайную камеру под потолком. Протокол — STRIKE_V1.md §9.

Сеть и потеря те же, что в train.py: ролик с ударом — «мешок» окон (среднее двух лучших), остальное — «не удар».
Точность точек, пропавшие кадры и люди берутся с настоящих камер, чтобы синтетику нельзя было узнать по ним.

    python training/strike/train3d.py --lists             # списки роликов для сторожа утечек
    python training/strike/train3d.py --name n1 --seed 1
Выход: runs/strike/<name>/{model.pt, log.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "training/strike")]

import data as D  # noqa: E402
from train import auc, augment, cached, make_net  # noqa: E402

LISTS = ROOT / "data/splits"
STRIKE = (24, 50, 51, 102, 106)
BAG = 12                                                     # окон на человека в мешке


def listed(name: str) -> list[Path]:
    """Скелеты роликов из списка: у сторожа утечек и у обучения один и тот же файл."""
    at = [D.MEVA, D.TRACE]
    return [next(d / f"{v}.npz" for d in at if (d / f"{v}.npz").exists()) for v in (LISTS / f"{name}.txt").read_text(encoding="utf-8").split()]


def write_lists() -> None:
    import csv

    real = sorted({r["clip_id"] for r in csv.DictReader((ROOT / "data/annotations/strike_dev.csv").open(encoding="utf-8"))})
    real = [c.replace("ucf-V", "ucf-vandalism").replace("ucf-B", "ucf-burglary") for c in real]
    rwf = sorted(p.stem for p in D.MEVA.glob("rwf-*.npz"))
    # спортзал G299 — тот же, что у G330 в dev; три ролика G508 похожи по кадрам на RWF (сторож утечек, §9)
    drop = {"mevamine-2018-03-05.10-05-01.bus.g508", "mevamine-2018-03-05.14-05-00.bus.g508", "mevav5-2018-03-05.11-20-01.bus.g508"}
    extra = [r["video_id"] for r in csv.DictReader((ROOT / "data/raw/fight_extra.csv").open(encoding="utf-8")) if r["label"] == "negative"]
    train = [p.stem for p in D.meva(("G336", "G424"))] + [v for v in extra if (D.MEVA / f"{v}.npz").exists()]
    for name, ids in (("strike_real_train", train), ("strike_meva_dev", [p.stem for p in D.meva(D.DEV_CAMS) if p.stem not in drop]),
                      ("strike_real_dev", real), ("strike_rwf_dev", rwf)):
        (LISTS / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        print(name, len(ids))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name")
    ap.add_argument("--lists", action="store_true")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--legs", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.lists:
        return write_lists()
    from vision.eval.leakguard import guard

    guard("strike-3d", train=["data/splits/strike_real_train.txt"], select=["data/splits/strike_meva_dev.txt"],
          check=["data/splits/strike_real_dev.txt", "data/splits/strike_rwf_dev.txt"], parents=["yolo-coco"])
    import torch

    import camera3d as C

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(dev).manual_seed(a.seed)

    # ---- NTU 3D, делим по людям
    d = np.load(ROOT / "data/processed/strike/ntu3d/index.npz")
    xyz = torch.from_numpy(np.load(ROOT / "data/processed/strike/ntu3d/xyz.npy")).to(dev)
    vid, start, length = d["vid"], d["start"], d["len"]
    act, who = np.array([int(v[17:20]) for v in vid]), np.array([int(v[9:12]) for v in vid])
    val_p = D.val_people()
    isval, pos = np.isin(who, list(val_p)), np.isin(act, STRIKE)
    clips = {}
    for i in np.flatnonzero(pos & ~isval):                    # мешок — ролик: кто из двоих бьёт, не указано
        clips.setdefault(vid[i], []).append(i)
    bags, negs = list(clips.values()), np.flatnonzero(~pos & ~isval)
    hard = np.ones(len(negs))

    # ---- окна настоящих камер: RGB NTU, обычная жизнь (Bus Violence, AIRTLab, MEVA), MEVA dev
    files = sorted(D.POSES.glob("*.npz"))
    tr, va = [f for f in files if D.person(f.stem) not in val_p], [f for f in files if D.person(f.stem) in val_p]
    assert not {D.person(f.stem) for f in tr} & {D.person(f.stem) for f in va} and not set(who[~isval]) & val_p
    Xt, Vt, _, _ = cached("ntu_train", tr, 2)
    Xm, *_ = cached("real_train3", listed("strike_real_train"), 2)
    Xd, Vd, Td, Id = cached("meva_dev3", listed("strike_meva_dev"), 2)
    yt = np.array([D.action(f.stem) == 24 for f in tr])
    order = np.argsort(Vt, kind="stable")
    bounds = np.searchsorted(Vt[order], np.arange(len(tr) + 1))
    rgb_bags = [order[bounds[i]:bounds[i + 1]] for i in np.flatnonzero(yt) if bounds[i + 1] > bounds[i]]
    rgb_neg = np.flatnonzero(~yt[Vt])
    w_m = np.ones(len(Xm))

    def pattern(n, r):
        """Точность точек и кадры без скелета: половина с обычной жизни, половина с RGB NTU."""
        k = np.concatenate([Xm[r.integers(len(Xm), size=n // 2)], Xt[r.integers(len(Xt), size=n - n // 2)]])
        r.shuffle(k)
        c = k[..., 7:].reshape(n, 16, 17, 3)[..., 2].astype(np.float32)
        c[k[..., 1] == 0] = -1
        return torch.from_numpy(c).to(dev)

    def synth(body, end, speed, cam, r, gen):
        t = lambda v, k=torch.float32: torch.as_tensor(np.asarray(v), dtype=k, device=dev)      # noqa: E731
        return C.windows3d(xyz, t(start[body], torch.long), t(length[body], torch.long), t(end), t(speed), cam, pattern(len(body), r), gen)

    def ends(i, step):
        last = (length[i] - 1) / C.FPS15
        return np.arange(min(0.7, last), last + 1e-6, step)

    # ---- val: одна и та же камера под потолком для каждого ролика
    r0, g0 = np.random.default_rng(7), torch.Generator(dev).manual_seed(7)
    vp = sorted(set(vid[pos & isval]))
    vn = sorted(r0.choice(sorted(set(vid[~pos & isval])), 2000, replace=False))
    yv, num = np.r_[np.ones(len(vp), bool), np.zeros(len(vn), bool)], {v: i for i, v in enumerate(vp + vn)}
    body, end, Vv = [], [], []
    for i in np.flatnonzero(isval):
        if vid[i] in num:
            e = ends(i, 0.25)
            body += [i] * len(e)
            end += list(e)
            Vv += [num[vid[i]]] * len(e)
    Vv = np.array(Vv)
    cam_v = C.cameras(len(num), g0, dev, 1.0)[torch.from_numpy(Vv).to(dev)]
    Xv = np.concatenate([synth(np.array(body[k:k + 4096]), end[k:k + 4096], np.ones(len(body[k:k + 4096])), cam_v[k:k + 4096], r0, g0)
                         .half().cpu().numpy() for k in range(0, len(body), 4096)])
    av = np.array([int(v[17:20]) for v in vp + vn])
    print(f"3D: ударов {len(bags)} роликов, обычных {len(negs)}; RGB NTU: ударов {len(rgb_bags)}; обычная жизнь {len(Xm)} окон; "
          f"val: {yv.sum()} ударов, {(~yv).sum()} обычных, {len(Xv)} окон", flush=True)

    net = make_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps)
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def score(X):
        net.eval()
        with torch.inference_mode():
            return np.concatenate([net(torch.from_numpy(X[i:i + 4096].astype(np.float32)).to(dev)).cpu().numpy() for i in range(0, len(X), 4096)])

    dev_h, log, best = len(listed("strike_meva_dev")) / 12, [], (-1.0, None)
    out = ROOT / "runs/strike" / a.name
    out.mkdir(parents=True, exist_ok=True)
    for ep in range(1, a.epochs + 1):
        t0, tot = time.time(), 0.0
        if ep > 2:
            w_m = 0.05 + 1 / (1 + np.exp(-score(Xm)))
        net.train()
        for _ in range(a.steps):
            body, end, own = [], [], []
            for n, b in enumerate(rng.integers(len(bags), size=64)):
                for i in bags[b]:
                    e = ends(i, 0.25)
                    e = np.sort(rng.choice(e, BAG, replace=False)) if len(e) > BAG else e
                    body += [i] * len(e)
                    end += list(e)
                    own += [n] * len(e)
            np_ = len(body)
            ni = rng.choice(len(negs), 320, p=hard / hard.sum())
            last = (length[negs[ni]] - 1) / C.FPS15
            body += list(negs[ni])
            end += list(np.minimum(0.7, last) + rng.random(320) * (last - np.minimum(0.7, last)))
            grp = np.r_[own, 64 + np.arange(320)]              # у мешка одна камера и один темп
            cam = C.cameras(384, g, dev)[torch.from_numpy(grp).to(dev)]
            x3 = synth(np.array(body), end, (0.6 + 0.9 * rng.random(384))[grp], cam, rng, g)
            rb = [rgb_bags[i] for i in rng.integers(len(rgb_bags), size=16)]
            own = torch.from_numpy(np.r_[own, 64 + np.repeat(np.arange(16), [len(b) for b in rb])]).to(dev)
            xr = torch.from_numpy(np.concatenate([Xt[np.concatenate(rb)], Xt[rng.choice(rgb_neg, 96)],
                                                  Xm[rng.choice(len(Xm), 256, p=w_m / w_m.sum())]]).astype(np.float32)).to(dev)
            nr = sum(len(b) for b in rb)
            z = net(augment(torch.cat([x3[:np_], xr[:nr], x3[np_:], xr[nr:]]), g, a.legs))
            zp, zn = z[:np_ + nr], z[np_ + nr:]
            p = torch.stack([zp[own == i].topk(min(2, int((own == i).sum()))).values.mean() for i in range(80)])
            loss = bce(p, torch.ones_like(p)) + bce(zn, torch.zeros_like(zn))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sch.step()
            tot += float(loss.detach())
            hard[ni] = 0.5 * hard[ni] + 0.5 * (0.1 + torch.sigmoid(zn[:320].detach()).cpu().numpy())
        pv, pd = score(Xv), score(Xd)
        clip = np.full(len(yv), -99.0)
        np.maximum.at(clip, Vv, pv)
        lo, hi = float(np.quantile(pd, .5)), float(pd.max()) + 1e-3
        for _ in range(25):                                    # наименьший порог с <= 1 ложным в час на MEVA dev
            mid = (lo + hi) / 2
            n = sum(len(D.events(Td[Vd == i], Id[Vd == i], pd[Vd == i], mid)) for i in range(Vd.max() + 1))
            lo, hi = (mid, hi) if n > dev_h else (lo, mid)
        thr = max(hi, float(np.quantile(clip[~yv], 0.95)))
        rec = float((clip[yv] >= thr).mean())
        log.append({"ep": ep, "loss": round(tot / a.steps, 4), "auc": round(auc(clip, yv.astype(float)), 4), "thr": round(thr, 2),
                    "thr_meva": round(hi, 2), "recall": round(rec, 3), "ntu_fp": round(float((clip[~yv] >= thr).mean()), 4),
                    "by_action": {int(k): round(float((clip[av == k] >= thr).mean()), 2) for k in STRIKE}})
        print(log[-1], f"{time.time() - t0:.0f} с", flush=True)
        if rec >= best[0]:
            best = (rec, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep, thr)
    torch.save({"state_dict": best[1], "arch": "StrikeNet", "epoch": best[2], "thr": best[3], "args": vars(a)}, out / "model.pt")
    (out / "log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"лучшая эпоха {best[2]}: порог {best[3]:.3f}, найдено на val {best[0]:.3f} -> {out / 'model.pt'}")


if __name__ == "__main__":
    main()
