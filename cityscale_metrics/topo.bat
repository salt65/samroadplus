@echo off

REM source directory
set dir=%~1

uv run python ./topo/main.py -savedir %dir%
uv run python ./topo.py -savedir %dir%
