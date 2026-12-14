#FROM ubuntu:noble

#RUN apt-get update && apt-get install --yes \
    #git \
    #locales \
    #python3-pip \
    #python3-full \
    #python3-gdal \
    #python3-dev \
    #libcairo2-dev \
    #pkg-config \
    #libgirepository1.0-dev

#RUN locale-gen en_US.UTF-8
#ENV LANG=en_US.UTF-8 LANGUAGE=en_US:en LC_ALL=en_US.UTF-8

#RUN userdel -r ubuntu
#ARG uid=1000
#ARG gid=1000
#RUN groupadd -g $gid nens && useradd -lm -u $uid -g $gid nens

#VOLUME /code
#WORKDIR /code
#USER nens
#ENV PATH=/code/.venv/bin:$PATH


############### WHEELBUILDER IMAGE ###############
FROM python:3.12-slim-trixie AS builder

RUN apt-get update && \
    apt-get install --no-install-recommends -y \
    build-essential \
    libgdal-dev \
    && rm -rf /var/lib/apt/lists/*

COPY wheel.txt wheel.txt
# The following forces wheel packages (currently, only GDAL[numpy]) to build against Numpy 2.*.
# This following the advice from the Numpy docs: "When you build wheels for your package using
# a NumPy 2.x version at build time, those will work with NumPy 1.xx."
# https://numpy.org/doc/stable/user/building.html#numpy-2-0-specific-advice
RUN pip install numpy==2.* setuptools && pip wheel --no-build-isolation -w /wheels -r wheel.txt


############### DEPENDENCY IMAGE ###############
FROM python:3.12-slim-trixie AS base

ENV LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUNBUFFERED=1
RUN pip install -U pip setuptools uv wheel && \
    apt-get update && \
    apt-get install --no-install-recommends -y \
    libgdal36 \
    && rm -rf /var/lib/apt/lists/*

# Create a nens user and group, with IDs matching those of the developer.
# The default values can be overridden at build-time via:
#
# docker-compose build --build-arg UID=`id -u` --build-arg GID=`id -g` web
#
# The -l option is to fix a problem with large user IDs (e.g. 1235227245).
# https://forums.docker.com/t/run-adduser-seems-to-hang-with-large-uid/27371/3
# https://github.com/moby/moby/issues/5419
ARG UID=1000
ARG GID=1000
RUN groupadd -g $GID nens && useradd -lm -u $UID -g $GID -s /sbin/nologin nens
WORKDIR /code

COPY --from=builder /wheels/ /wheels/
COPY --chown=nens:nens requirements.txt requirements.txt
RUN uv pip install -r requirements.txt -f /wheels --system --no-cache-dir --compile-bytecode

############### DEV IMAGE ###############
# install dev requirements, copy code and install editable
# actual code will be mounted via compose

FROM base AS dev

COPY --chown=nens:nens requirements.dev.txt requirements.dev.txt
RUN uv pip install -r requirements.dev.txt --system --only-binary :all:

COPY --chown=nens:nens . /code/
RUN uv pip install -e . --no-deps --system --no-cache-dir --compile-bytecode

USER nens
