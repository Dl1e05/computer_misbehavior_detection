.DEFAULT_GOAL := help
.PHONY: help install dev build preview typecheck lint format format-check check api-types media-up media-down media-logs clean

help: ## Список команд
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-14s %s\n", $$1, $$2}'

install: ## Установить зависимости
	npm install

dev: ## Dev-сервер на http://localhost:5173/app/
	npm run dev

build: ## Production-сборка в dist/
	npm run build

preview: ## Просмотр production-сборки
	npm run preview

typecheck: ## Проверка типов
	npm run typecheck

lint: ## ESLint
	npm run lint

format: ## Отформатировать код Prettier
	npm run format

format-check: ## Проверить форматирование
	npm run format:check

check: typecheck lint format-check build ## Все проверки

api-types: ## Сгенерировать типы API (backend должен быть запущен на :8000)
	npm run gen:api

media-up: ## Запустить тестовый MediaMTX с потоком cam-01 (нужен Docker)
	docker compose -f dev/compose.yaml --profile ui up -d mediamtx

media-down: ## Остановить тестовый MediaMTX
	docker compose -f dev/compose.yaml down

media-logs: ## Логи тестового MediaMTX
	docker compose -f dev/compose.yaml --profile ui logs -f --tail 50 mediamtx

clean: ## Удалить dist/ и кэш Vite
	rm -rf dist node_modules/.vite
