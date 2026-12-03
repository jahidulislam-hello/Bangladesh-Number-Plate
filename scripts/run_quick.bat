@echo off
cd /d %~dp0\..
py -3 src\run_all.py --quick
pause
