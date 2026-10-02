@echo off
REM v15 post-close processing (scheduled 13:40 TW weekdays): build 1m bars
REM and the daily quality report for today's collected session.
REM Data collection pipeline only - no orders, no broker APIs.
REM Resolve the repo root from this file's own location, so the task
REM follows whichever root it is scheduled from. Since the 2026-10-02
REM consolidation that is the single canonical root, AI-Quant.
cd /d "%~dp0..\.."
.venv\Scripts\python.exe research\intraday_collector\build_1m_bars.py
.venv\Scripts\python.exe research\intraday_collector\quality_report.py
