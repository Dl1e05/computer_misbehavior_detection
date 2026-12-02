# Frontend

Фронтенд часть проекта computermisbehaviordetection (Crimetor).

Веб-интерфейс оператора видеонаблюдения: обзор, камеры, карта кампуса, журнал и карточки инцидентов, статистика, администрирование. Получает данные из `backend` через API (`/api/v1`). Интерфейс на русском языке.

Сейчас готов каркас (FE-01): оболочка приложения (боковое меню и верхняя панель), экран входа, маршруты, базовые компоненты и слой API. Страницы разделов - заглушки "Раздел в разработке".

## Стек

- Vite, React, TypeScript (strict)
- Tailwind CSS v4 (токены дизайна в `src/styles/theme.css`)
- TanStack Router (файловые маршруты) и TanStack Query
- `openapi-fetch` + `openapi-typescript` для типизированного клиента API
- Шрифты Inter и Source Serif 4 подключены локально через Fontsource (без запросов к Google Fonts)
- ESLint (flat config) и Prettier

## Локальный запуск (dev)

Нужен Node.js 20.19+ (проверено на Node 24) и npm.

1. Установить зависимости:
   ```bash
   npm install
   ```
2. Запустить backend на `localhost:8000` (см. `backend/README.md`). Без него интерфейс откроется, но индикатор в верхней панели покажет "НЕТ СВЯЗИ".
3. Запустить dev-сервер:
   ```bash
   npm run dev
   ```
   Запросы `/api/*` проксируются на `http://localhost:8000`. Другой адрес backend задается переменной `VITE_API_PROXY_TARGET` (например, в `.env.local`, файл в `.gitignore`):
   ```
   VITE_API_PROXY_TARGET=http://localhost:8001
   ```

Индикатор LIVE раз в 15 секунд опрашивает `GET /api/v1/health/live`: связь есть - красная пульсирующая точка и "LIVE", связи нет - серая точка и "НЕТ СВЯЗИ". Часы показываются в обоих состояниях.

Вход пока не работает: формы нет куда отправлять (API авторизации еще нет). Имя пользователя, роль и счетчики в меню берутся из заглушки `src/app/session-placeholder.ts`.

## Типы API

Типы клиента лежат в `src/shared/api/schema.gen.ts` и генерируются из OpenAPI backend (нужен запущенный backend):

```bash
npm run gen:api
```

Файл не правится руками. Сейчас в нем только `GET /api/v1/health/live`: его сгенерировали из роутера backend без запуска сервера. Перегенерируйте после появления новых эндпоинтов.

## Проверки

```bash
npm run lint         # ESLint
npm run typecheck    # tsc -b
npm run build        # tsc -b && vite build
npm run format:check # Prettier (npm run format - исправить)
```

`src/routeTree.gen.ts` создает плагин TanStack Router при `npm run dev` и `npm run build`. Файл коммитится, руками не правится.

## Структура

```
src/
  app/          провайдеры, роутер, query client, заглушка сессии
  routes/       файловые маршруты TanStack Router (/login и /_app/* внутри оболочки)
  layouts/      оболочка приложения: боковое меню, верхняя панель, LIVE
  features/     экраны и формы (пока только вход)
  entities/     доменные типы, подписи и стили (инциденты, пользователи)
  shared/
    api/        клиент openapi-fetch, сгенерированная схема, проверка связи с backend
    ui/         базовые компоненты и иконки
    lib/        мелкие хуки
  styles/       токены дизайна и глобальные стили
```
