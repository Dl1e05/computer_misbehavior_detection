"""Энролмент Базы лиц: фото людей с письменным согласием -> векторы -> База лиц BE.

    python scripts/enroll_faces.py --init       # создать папки и пустой data/faces/consents.csv
    # заполнить consents.csv (по строке на человека), фото — data/faces/enroll/<person_id>/*.jpg (3–5 штук)
    python scripts/enroll_faces.py              # посчитать векторы -> data/faces/enrolled.json
    python scripts/enroll_faces.py --push       # то же и отправить в BE (логин администратора спросит)
    python scripts/enroll_faces.py --forget ivanov   # человек отозвал согласие: стереть в BE и локально

Без действующего согласия в consents.csv фото не обрабатываются (ТЗ 10.1, 13.4). В BE уходят векторы и
данные согласия, сами фото — нет. Всё в data/faces не попадает в git.

На каждое фото: ok + embedding (512, норма 1) + quality, или rejected + причина
(no_face / several_faces / too_small / low_det_score / low_quality / unreadable /
not_like_others — фото не похоже на остальные фото этого человека: чужое фото в папке).
Если двое разных людей слишком похожи друг на друга — предупреждение (перепутали папки или один человек дважды).
Тот же скрипт пересчитывает базу при смене embedding_model_version.
Открытый датасет (LFW) для проверки скрипта: --public-dataset — без согласий, отправить такое в BE нельзя.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision.face.consents import load_consents, write_template  # noqa: E402
from vision.face.face_db_client import FaceDbClient, FaceDbError, State, forget, push  # noqa: E402
from vision.face.face_service import FaceService  # noqa: E402
from vision.face.gallery import Gallery  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_image(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)          # cv2.imread не любит кириллицу в пути
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def api_url() -> str:
    cfg = yaml.safe_load((ROOT / "configs/app.yaml").read_text(encoding="utf-8")).get("backend", {})
    return os.getenv("BACKEND_API_URL") or cfg.get("api_url", "http://localhost:8080/api/v1")


def connect(url: str) -> FaceDbClient:
    client = FaceDbClient(url)
    print(f"BE: {url}")
    login = os.getenv("BE_ADMIN_LOGIN") or input("логин администратора: ").strip()
    client.login(login, os.getenv("BE_ADMIN_PASSWORD") or getpass.getpass("пароль: "))
    return client


def embed(service: FaceService, src: Path, photos: list[Path], same_min: float) -> list[dict]:
    records = []
    for f in photos:
        img = read_image(f)
        rec = {"person_id": f.relative_to(src).parts[0], "file": f.relative_to(src).as_posix(),
               "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
               "embedding_model_version": service.model_version}
        if img is None:
            rec.update(status="rejected", reason="unreadable")
        else:
            r = service.enroll(img)
            if r.usable:
                rec.update(status="ok", quality=r.quality,
                           embedding=[round(float(v), 6) for v in r.embedding])
            else:
                rec.update(status="rejected", reason=r.reason)
        records.append(rec)

    # согласованность: все фото записи должны быть одним человеком (нужно >= 3 фото, чтобы понять, какое лишнее)
    by_person: dict[str, list[dict]] = {}
    for rec in records:
        if rec["status"] == "ok":
            by_person.setdefault(rec["person_id"], []).append(rec)
    for recs in by_person.values():
        vecs = [np.array(r["embedding"], np.float32) for r in recs]
        for i, rec in enumerate(recs):
            others = [float(vecs[i] @ v) for j, v in enumerate(vecs) if j != i]
            if not others:
                continue
            rec["same_person_sim"] = round(float(np.median(others)), 3)
            if rec["same_person_sim"] < same_min:
                if len(recs) >= 3:
                    rec.update(status="rejected", reason="not_like_others")
                    rec.pop("embedding")
                else:
                    rec["warning"] = "2 фото не похожи друг на друга — проверить вручную"
    return records


def look_alikes(path: Path, limit: float) -> list[tuple[str, str, float]]:
    """Пары РАЗНЫХ person_id с подозрительно похожими лицами: BE на них ответит «неоднозначно»."""
    g = Gallery.load(path)
    out = []
    for i, a in enumerate(g.people):
        for b in g.people[i + 1:]:
            sim = float((g.vectors[a] @ g.vectors[b].T).max())
            if sim >= limit:
                out.append((a, b, round(sim, 3)))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=str(ROOT / "data/faces/enroll"), help="папка <person_id>/<фото>")
    p.add_argument("--consents", default=str(ROOT / "data/faces/consents.csv"))
    p.add_argument("--out", default=str(ROOT / "data/faces/enrolled.json"))
    p.add_argument("--state", default=str(ROOT / "data/faces/be_state.json"), help="что уже отправлено в BE")
    p.add_argument("--same-min", type=float, default=0.3,
                   help="мин. медианное сходство фото с остальными фото того же человека")
    p.add_argument("--alike", type=float, default=0.4, help="сходство РАЗНЫХ людей, с которого предупреждать")
    p.add_argument("--init", action="store_true", help="создать папки и пустой consents.csv")
    p.add_argument("--push", action="store_true", help="отправить векторы в Базу лиц BE")
    p.add_argument("--forget", metavar="PERSON_ID", help="стереть человека в BE и его фото и векторы здесь")
    p.add_argument("--public-dataset", action="store_true", help="открытый датасет: без согласий и без --push")
    args = p.parse_args()
    if args.public_dataset and args.push:
        p.error("--push только для людей с согласием: с --public-dataset нельзя")

    src, out = Path(args.src), Path(args.out)
    if args.init:
        src.mkdir(parents=True, exist_ok=True)
        new = write_template(args.consents)
        print(f"фото:     {src / '<person_id>' / '*.jpg'}\nсогласия: {args.consents}{'' if new else ' (уже есть, не трогаю)'}")
        return
    try:
        if args.forget:
            forget_person(args, src, out)
            return
        consents = load_consents(args.consents)
    except (ValueError, FaceDbError) as e:
        p.error(str(e))

    if not src.is_dir():
        p.error(f"нет папки {src}: начни с --init")
    photos = sorted(f for f in src.rglob("*") if f.suffix.lower() in IMAGE_EXT and f.parent != src)
    if not args.public_dataset:
        skipped = {}
        for pid in sorted({f.relative_to(src).parts[0] for f in photos}):
            problem = "нет строки в consents.csv" if pid not in consents else consents[pid].problem()
            if problem:
                skipped[pid] = problem
                print(f"пропущен {pid}: {problem}")
        photos = [f for f in photos if f.relative_to(src).parts[0] not in skipped]
    if not photos:
        p.error(f"в {src} нет фото людей с действующим согласием (<person_id>/<фото>, consents.csv)")

    cfg = dict(yaml.safe_load((ROOT / "configs/app.yaml").read_text(encoding="utf-8"))["face"])
    cfg["det_size"] = cfg.get("enroll_det_size", 640)        # целые фото, не маленькие кропы
    if os.getenv("ML_DEVICE", "").lower() == "cpu":
        cfg["device"] = "cpu"
    service = FaceService.from_config(cfg)
    records = embed(service, src, photos, args.same_min)

    stats: Counter = Counter()
    for rec in records:
        stats[rec["status"] if rec["status"] == "ok" else rec["reason"]] += 1
        info = rec.get("quality", rec.get("reason"))
        extra = f"  сходство со своими {rec['same_person_sim']}" if "same_person_sim" in rec else ""
        print(f"{rec['status']:8} {rec['file']:40} {info}{extra}{'  ! ' + rec['warning'] if 'warning' in rec else ''}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "embedding_model_version": service.model_version,
                               "records": records}, ensure_ascii=False, indent=1), encoding="utf-8")
    people = Counter(r["person_id"] for r in records if r["status"] == "ok")
    print(f"\nфото: {len(records)}, итог: {dict(stats)}, людей с вектором: {len(people)} -> {out}")
    few = sorted(pid for pid, n in people.items() if n < 3)
    if few:
        print(f"меньше 3 пригодных фото (узнавать будет хуже): {', '.join(few)}")
    for a, b, sim in look_alikes(out, args.alike):
        print(f"! {a} и {b} очень похожи ({sim}): перепутаны папки, один человек дважды или близнецы")

    if args.push:
        try:
            client = connect(api_url())
            try:
                res = push(client, State(args.state, client.base), consents, records)
            finally:
                client.logout()
        except FaceDbError as e:
            p.exit(1, f"не отправлено: {e}\nЧто успело уйти — запомнено, повтори команду.\n")
        print(f"BE: новых людей {len(res.created)}, векторов отправлено {res.vectors}, уже были {res.already}")
        for pid, why in res.skipped.items():
            print(f"  не отправлен {pid}: {why}")


def forget_person(args, src: Path, out: Path) -> None:
    pid = args.forget
    folder = (src / pid).resolve()
    if folder.parent != src.resolve():
        raise ValueError(f"person_id '{pid}' — не имя папки")
    probe, probes = src.parent / "probe" / pid, src.parent / "results/probes.json"
    if input(f"Стереть «{pid}» в BE и удалить {folder} с фото и {probe} с роликами? "
             "Введи person_id для подтверждения: ").strip() != pid:
        print("отменено")
        return
    client = connect(api_url())
    try:
        found = forget(client, State(args.state, client.base), pid)
    finally:
        client.logout()
    print("BE: удалён, согласие отозвано, векторы стёрты" if found else "в BE такого человека нет")
    for d in (folder, probe):
        if d.is_dir():
            shutil.rmtree(d)
    for path, key in ((out, "person_id"), (probes, "who")):
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            data["records"] = [r for r in data["records"] if r[key] != pid]
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"локально: фото, ролики и векторы удалены; убери строку «{pid}» из {args.consents}")


if __name__ == "__main__":
    main()
