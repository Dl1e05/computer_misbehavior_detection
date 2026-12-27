"""Сторож утечек: проверить ДО обучения или замера, что модель не видела то, на чём её проверяют. Описание — docs/LEAKS.md.

    python scripts/leak_guard.py check план.yaml                 # сверить; код выхода 1 — запускать нельзя
    python scripts/leak_guard.py run план.yaml -- команда ...     # команда запустится, только если чисто; test сразу записан потраченным
    python scripts/leak_guard.py model fight-k --on data/splits/fight_ubi_dev.txt     # видела ли готовая модель этот набор
    python scripts/leak_guard.py split --from "таблица.csv[role=dev]" --k 5 --out части.csv       # поделить без утечки
    python scripts/leak_guard.py status                          # какие модели описаны и какие test потрачены

План: name, kind (dev|test), train, select, check, parents, accept_lost (почему можно без непрочитанных файлов).
Отчёт и списки «что убрать» — reports/leaks/guard/<имя>/.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision.eval import leakguard as G  # noqa: E402

KEYS = {"name", "kind", "train", "select", "check", "parents", "accept_lost"}


def plan(path: str) -> dict:
    import yaml
    p = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if extra := set(p) - KEYS:
        raise G.LeakError(f"в плане непонятные поля: {', '.join(sorted(extra))}")
    return p


def cmd_run(a) -> int:
    p, cmd = plan(a.plan), a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        raise G.LeakError("нет команды после --")
    G.guard(**p)
    if p.get("kind") == "test":                                   # до запуска: оборванный прогон тоже тратит test
        for s in [p["check"]] if isinstance(p["check"], str) else p["check"]:
            G.spend(p["name"], s, ", ".join(p.get("parents") or [p["name"]]), "записал leak_guard.py run")
    return subprocess.call(cmd, cwd=ROOT)


def cmd_split(a) -> int:
    clips = G.resolve(a.src)
    part, chunks = G.split(clips, a.k)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "file", "part", "chunk"])
        num = {v: n for n, ch in enumerate(chunks) for v in ch}
        w.writerows([c.id, c.file, part[c.id], num[c.id]] for c in clips)
    print(f"роликов {len(clips)}, связанных кусков {len(chunks)}, по частям: {[list(part.values()).count(k) for k in range(a.k)]} -> {a.out}")
    if len(chunks[0]) > len(clips) / a.k:
        print(f"ВНИМАНИЕ: самый большой кусок — {len(chunks[0])} роликов ({len(chunks[0]) / len(clips):.0%}). Возможно, это цепочка похожих, а не "
              "одно место: посмотреть глазами, разные пары записать в data/splits/leak_reviewed.csv")
    return 0


def cmd_status() -> int:
    import yaml
    for n, m in yaml.safe_load((ROOT / "data/splits/lineage.yaml").read_text(encoding="utf-8")).items():
        print(f"{n:22} училась на {len(G.resolve(m.get('saw'))):6} | выбор по {len(G.resolve(m.get('chose'))):5} | основа: {', '.join(m.get('parents') or ['—'])}")
    print("\nпотраченные test:")
    for r in G.spent():
        print(f"  {r['name']:22} {r['date']:14} {r['model']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("check").add_argument("plan")
    r = sub.add_parser("run")
    r.add_argument("plan")
    r.add_argument("command", nargs=argparse.REMAINDER)
    m = sub.add_parser("model")
    m.add_argument("models", nargs="+")
    m.add_argument("--on", nargs="+", required=True)
    s = sub.add_parser("split")
    s.add_argument("--from", dest="src", nargs="+", required=True)
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--out", required=True)
    sub.add_parser("status")
    a = ap.parse_args()
    try:
        if a.what == "check":
            G.guard(**plan(a.plan))
        elif a.what == "model":
            G.guard("_".join(a.models) + "__" + Path(a.on[0].split("[")[0]).stem, parents=a.models, check=a.on)
        elif a.what == "run":
            return cmd_run(a)
        elif a.what == "split":
            return cmd_split(a)
        else:
            return cmd_status()
    except G.LeakError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
