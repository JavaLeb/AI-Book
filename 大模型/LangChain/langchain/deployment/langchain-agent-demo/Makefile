.PHONY: help setup backend web build docker

help:
	@echo "make setup    安装前后端依赖"
	@echo "make backend  启动后端 (http://127.0.0.1:2024)"
	@echo "make web      启动前端 (http://localhost:3000)"
	@echo "make build    生产构建前端"
	@echo "make docker   构建前端镜像"

setup:
	cd backend && uv sync
	cd frontend && npm install

backend:
	cd backend && .venv/bin/langgraph dev --port 2024

web:
	cd frontend && npm run dev

build:
	cd frontend && npm run build

docker:
	cd frontend && docker build -t travel-agent-web:latest .
