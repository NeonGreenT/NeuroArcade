@echo off
cd /d "%~dp0"
echo Starte NeuroArcade Dev-Server auf http://localhost:5173 ...
start "" "http://localhost:5173"
npm run dev
