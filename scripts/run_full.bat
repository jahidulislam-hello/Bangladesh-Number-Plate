@echo off
cd /d %~dp0\..
py -3 src\run_all.py --epochs 50 --batch 2 --device cpu
pause
