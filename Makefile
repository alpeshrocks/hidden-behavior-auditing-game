.PHONY: setup lint typecheck test check results demo report

export TORCH_THREADS ?= 4

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

# The whole game in order. The audit stages never read the key; `behaviour` reveals it.
results:
	scripts/until_done.sh uv run audit base --max-seconds 480
	uv run audit commit
	scripts/until_done.sh uv run audit family --max-seconds 480
	QUEUE_MINUTES=20 scripts/queue.sh uv run audit audit original
	scripts/until_done.sh uv run audit safety --max-seconds 480
	QUEUE_MINUTES=20 scripts/queue.sh uv run audit audit safety
	scripts/until_done.sh uv run audit behaviour --max-seconds 480
	uv run audit report

report:
	uv run audit report

demo:
	uv run audit demo | tee docs/demo.txt
