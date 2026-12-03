# The pipeline: Python 3.12 with the locked dependencies, run as a non-root user.
FROM astral/uv:0.13.6-python3.12-trixie-slim

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never

RUN useradd --create-home app
WORKDIR /app
RUN chown app /app
USER app

# Dependencies first, so a code change doesn't reinstall them.
COPY --chown=app pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --locked --no-install-project

COPY --chown=app . .
RUN uv sync --locked

# Secrets come from .env at run time (compose.yaml), never from the image.
CMD ["uv", "run", "python", "scripts/smoke_langgraph.py"]
