# Узел ML (scripts/run_node.py): камеры из BE, видео с MediaMTX, события в MQTT.
# Сервиса для образа в compose стенда (backend/compose.yaml) пока нет: он появится при интеграции ML
# со стендом (README, «Что ещё не подключено»). Собрать вручную: docker build -t cmd-ml ml
# NVIDIA GPU: Docker Desktop + WSL2 или NVIDIA Container Toolkit; без видеокарты ML_DEVICE=cpu, медленно.
#
# В образе только код, конфиги и библиотеки. Веса (weights/, не в git) монтируются
# томом, настройки приходят из окружения, ml/.env в образ не попадает.
# PyTorch cu132 несёт свои библиотеки CUDA (пакеты nvidia-*): от хоста нужен только драйвер.

FROM python:3.13-slim-bookworm AS build

# insightface собирается из исходников (C++ и Cython).
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Колёса PyTorch и CUDA — несколько ГБ: кэш pip (BuildKit) переживает
# оборванную сборку, повтор не качает заново то, что уже скачано. Зависшее
# соединение обрывается через 60 с и повторяется.
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=60 \
    PIP_RETRIES=10

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip setuptools wheel cython \
    && pip install -r /tmp/requirements.txt

# Лица (onnxruntime) на CUDA. insightface тянет CPU-шный onnxruntime, а он
# перетирает модуль onnxruntime-gpu: оставляем только GPU-версию (без NVIDIA
# она сама работает на CPU). Ей нужен libcurand, которого PyTorch cu132 не
# ставит; остальные библиотеки CUDA 13 — от PyTorch (LD_LIBRARY_PATH ниже).
# Отдельный слой: большой слой выше остаётся в кэше.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip uninstall -y onnxruntime \
    && pip install --force-reinstall --no-deps \
       "$(grep -i '^onnxruntime-gpu==' /tmp/requirements.txt)" \
    && pip install --no-deps nvidia-curand==10.4.5.76


FROM python:3.13-slim-bookworm AS runtime

# libGL и glib — для opencv-python; ffmpeg OpenCV несёт свой.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system ml \
    && useradd --system --gid ml --home-dir /cache --shell /usr/sbin/nologin ml \
    && mkdir -p /cache /ml/data /ml/weights \
    && chown ml:ml /cache /ml/data

COPY --from=build /opt/venv /opt/venv

WORKDIR /ml
COPY configs ./configs
COPY src ./src
COPY scripts/run_node.py ./scripts/run_node.py

# HOME=/cache: InsightFace качает buffalo_l в ~/.insightface при первом запуске
# (том ml_cache, чтобы не качать заново); туда же настройки Ultralytics.
# RTSP по TCP: по UDP кадры теряются между контейнерами и на Wi-Fi.
ENV PATH="/opt/venv/bin:$PATH" \
    LD_LIBRARY_PATH=/opt/venv/lib/python3.13/site-packages/nvidia/cu13/lib:/opt/venv/lib/python3.13/site-packages/nvidia/cudnn/lib \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/cache \
    YOLO_CONFIG_DIR=/cache/ultralytics \
    OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"

USER ml

CMD ["python", "scripts/run_node.py"]
