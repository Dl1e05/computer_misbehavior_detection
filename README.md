# computermisbehaviordetection

Система видеоаналитики: ML находит инциденты на видео камер, backend ведёт инциденты, тревоги и архив клипов, оператор работает в веб-интерфейсе.

```
камера / демо-ролик ─► MediaMTX ─┬─► браузер оператора (WebRTC)
                                 ├─► узел ML (RTSP) ─► MQTT ─► backend ─► интерфейс (WebSocket)
                                 └─► запись ─► архив клипов (MinIO)
backend ◄── узел ML раз в 30 с читает список включённых камер (GET /api/v1/ml/cameras-zones)
```

Подробно по частям: [`backend/README.md`](backend/README.md), [`frontend/README.md`](frontend/README.md), [`ml/README.md`](ml/README.md).

## Запуск всего проекта (Docker Compose)

Нужен Docker. Для ML на видеокарте — NVIDIA с драйвером: Docker Desktop (Windows, WSL2) или NVIDIA Container Toolkit (Linux).

1. Настройки: `cp .env.example .env` и заполнить пустые значения. Ключи подписи и `ML_SERVICE_TOKEN` — не короче 32 символов и все разные; сгенерировать:
   ```bash
   python -c "import secrets; print(secrets.token_urlsafe(48))"
   ```
   Если порт 8080 занят, задайте `GATEWAY_PORT` (например `8081`).
2. Запуск:
   ```bash
   docker compose up -d --build                  # backend, интерфейс, лендинг, медиасервер, хранилище
   docker compose --profile ml up -d --build     # + узел ML на GPU
   # без NVIDIA вместо этого: docker compose --profile ml-cpu up -d --build (медленно, для проверки пути)
   ```
   Первая сборка образа ML долгая (PyTorch с CUDA, ~10 ГБ). При первом старте узел скачивает модель лиц buffalo_l (том `ml_cache`).
3. Пользователь (пароль спросит, не короче 12 символов):
   ```bash
   docker compose run --rm -it api python -m app.dev.create_user --login admin --role ADMINISTRATOR
   docker compose run --rm -it api python -m app.dev.create_user --login operator --role OPERATOR
   ```
4. Открыть `http://localhost:8080/app/` (лендинг — `/`, API — `/api/v1/`). Администратор добавляет камеры в разделе «Камеры»; оператор видит инциденты.

### Веса ML и демо-камеры

Веса и видео не в git — их надо положить руками (получить у ML):

- `ml/weights/` — `yolo26n.pt`, `yolo26n-pose.pt`, `fire/1.0.0/model.pt`, `fight/1.0.0/{skeleton,video}.pt`. Контейнер ML читает папку с хоста. Нет весов огня — правило огня выключено, это видно в состоянии ML-узла.
- `ml/data/demo/` — демо-ролики, MediaMTX крутит их по кругу как камеры с тем же кодом: `cam-fire.mp4`, `cam-fall.avi`, `cam-fight.mp4`, `cam-hall.mp4` (толпа без инцидентов). Плюс `cam-01` — тестовая картинка, файл не нужен.

Чтобы ML анализировал демо-камеру, добавьте в интерфейсе камеру с тем же кодом (тип RTSP, адрес `rtsp://mediamtx:8554/<код>`). Узел ML подхватит её в течение 30 с; выключенную камеру он перестаёт обрабатывать.

Что ML отправляет в backend: **огонь**, **драка** (подозрение → подтверждение), **падение** — правила в `ml/configs/cameras.yaml` (`backend_rules`). Дым и новые типы (оставленный предмет, саботаж камеры и др.) ML пока только пишет в свой лог: backend их ещё не принимает.

### Проверка

```bash
docker compose ps                                     # всё Up, migrate и *-setup — Exited (0)
curl http://localhost:8080/api/v1/health/ready        # analytics: ok — узел ML на связи
docker compose logs -f ml                             # события ML: строки EVENT {...}
```

На странице «Состояние системы» видно ML-узел и камеры; новые инциденты появляются в журнале сразу (WebSocket).

### ML-узел на хосте вместо контейнера

MQTT (`1883`) и RTSP (`8554`) опубликованы на `127.0.0.1` для узла, запущенного из `ml/.venv` (например, для отладки). В `ml/.env` (шаблон `ml/.env.example`): `ML_SERVICE_TOKEN` и логин `MQTT_USER` / `MQTT_PASS` = `ML_MQTT_USERNAME` / `ML_MQTT_PASSWORD` из корневого `.env`, `BACKEND_API_URL=http://localhost:8080/api/v1`. Затем `cd ml && .venv/Scripts/python scripts/run_node.py`. Профиль `ml` при этом не запускайте — два узла с одним `node_id` будут мешать друг другу.

### Остановить и очистить

```bash
docker compose --profile ml down       # остановить (данные остаются)
docker compose --profile ml down -v    # и удалить данные: базу, клипы, записи, очередь MQTT
```
