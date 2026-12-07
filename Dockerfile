ARG PYTHON_BASE_IMAGE=python:3.11-slim
FROM ${PYTHON_BASE_IMAGE}

ARG PIP_INSTALL_ARGS=--no-cache-dir

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/timing-cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    USER=apollo \
    LOGNAME=apollo

WORKDIR /opt/apollo-timing

COPY pyproject.toml setup.py MANIFEST.in README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY src/ ./src/

USER root
RUN python -m pip install ${PIP_INSTALL_ARGS} .

WORKDIR /work
USER 10001:10001
ENTRYPOINT ["apollo-timing"]