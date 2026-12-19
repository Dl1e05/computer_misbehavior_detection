"""Реестр согласий: кого вообще можно заносить в Базу лиц (ТЗ 10.1, 13.4).

Файл data/faces/consents.csv (не в git), одна строка — одно согласие:

    person_id,display_label,granted_at,expires_at,confirmation_ref,basis
    ivanov,Иванов И.,2026-12-19,2027-06-30,папка-1/лист-3,Письменное согласие на обработку биометрии

person_id — имя папки с фото (data/faces/enroll/<person_id>/). Фото без действующей строки здесь не
обрабатываются. confirmation_ref — где лежит подписанное согласие (не сам документ).
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

COLUMNS = ["person_id", "display_label", "granted_at", "expires_at", "confirmation_ref", "basis"]
SCOPE = "identification"                     # область согласия, которую требует BE для поиска
_PERSON_ID = re.compile(r"^[\w.\-]{1,64}$")  # имя папки: без слэшей и пробелов


@dataclass(frozen=True)
class Consent:
    person_id: str
    display_label: str
    granted_at: datetime                     # с часовым поясом
    expires_at: datetime
    confirmation_ref: str
    basis: str

    def problem(self, now: datetime | None = None) -> str | None:
        """Почему по этому согласию сейчас нельзя работать; None — можно."""
        now = now or datetime.now(timezone.utc)
        if self.expires_at <= self.granted_at:
            return "срок заканчивается раньше, чем начался"
        if self.granted_at > now:
            return f"согласие ещё не началось ({self.granted_at:%Y-%m-%d})"
        if self.expires_at <= now:
            return f"срок согласия истёк ({self.expires_at:%Y-%m-%d})"
        return None


def _when(text: str, end_of_day: bool) -> datetime:
    """«2026-12-19» — местный день (конец срока — включительно) или полное ISO-время."""
    dt = datetime.fromisoformat(text)
    if len(text) <= 10 and end_of_day:
        dt += timedelta(days=1)
    return dt if dt.tzinfo else dt.astimezone()


def load_consents(path: str | Path) -> dict[str, Consent]:
    """consents.csv -> {person_id: согласие}. Ошибка в файле — ValueError с номером строки."""
    path = Path(path)
    if not path.exists():
        return {}
    out: dict[str, Consent] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        sample = f.readline()
        f.seek(0)
        reader = csv.DictReader(f, delimiter=";" if sample.count(";") > sample.count(",") else ",")   # Excel (RU) — «;»
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name}: нет колонок {missing}")
        for n, row in enumerate(reader, 2):
            v = {c: (row.get(c) or "").strip() for c in COLUMNS}
            if not any(v.values()):
                continue
            empty = [c for c in COLUMNS if not v[c]]
            if empty:
                raise ValueError(f"{path.name}, строка {n}: пусто в {empty}")
            if not _PERSON_ID.match(v["person_id"]):
                raise ValueError(f"{path.name}, строка {n}: person_id '{v['person_id']}' — только буквы, цифры, _ . -")
            if v["person_id"] in out:
                raise ValueError(f"{path.name}, строка {n}: person_id '{v['person_id']}' повторяется")
            try:
                granted, expires = _when(v["granted_at"], False), _when(v["expires_at"], True)
            except ValueError as e:
                raise ValueError(f"{path.name}, строка {n}: дата должна быть ГГГГ-ММ-ДД ({e})") from e
            out[v["person_id"]] = Consent(v["person_id"], v["display_label"], granted, expires,
                                          v["confirmation_ref"], v["basis"])
    return out


def write_template(path: str | Path) -> bool:
    """Пустой consents.csv с заголовком; существующий не трогаем."""
    path = Path(path)
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(",".join(COLUMNS) + "\n", encoding="utf-8-sig")
    return True
