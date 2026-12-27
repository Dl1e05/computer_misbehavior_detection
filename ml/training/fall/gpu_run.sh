#!/usr/bin/env bash
# Запуск на видеокарте с замком data/GPU_BUSY.txt: ждёт, пока уйдёт чужой замок и освободится память (FALL_MIN_MB, МБ), ставит свой, снимает свой при любом конце.
#   training/fall/gpu_run.sh "что запускаю" "прогноз" команда аргументы...
cd "$(dirname "$0")/../.." || exit 1
L=data/GPU_BUSY.txt; what="$1"; eta="$2"; shift 2
free_mb() { powershell.exe -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)" | tr -d '\r'; }
need=${FALL_MIN_MB:-3000}                # мало оперативной памяти — не стартуем: уроним чужие сессии
until [ ! -e "$L" ] && [ "$(free_mb)" -ge "$need" ] && ( set -C; printf 'тема: падение (FALL_V5)\nзапущено: %s\nначало: %s\nпрогноз: %s\npid-метка: fall-%s\n' \
        "$what" "$(date '+%F %H:%M')" "$eta" "$$" > "$L" ) 2>/dev/null; do sleep 20; done
trap 'grep -q "fall-'$$'" "$L" 2>/dev/null && rm -f "$L"' EXIT
trap 'exit 130' INT TERM
echo "видеокарта наша: $(date '+%H:%M')"
"$@"; rc=$?
echo "конец: $(date '+%H:%M'), код $rc"; exit $rc
