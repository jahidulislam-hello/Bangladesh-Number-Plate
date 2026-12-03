@echo off
cd /d %~dp0\..
echo ========================================================
echo Starting Smart DMP Traffic Law Enforcement & Hotlist System
echo ========================================================
"C:\Users\JahidulIslam\AppData\Local\Python\bin\python.exe" src\smart_dmp_system.py --samples 5
echo.
echo Opening Interactive Command Center Dashboard...
start "" "outputs\enforcement\dashboard.html"
pause
