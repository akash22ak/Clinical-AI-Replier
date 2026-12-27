@echo off
rem Run once after extracting the zip over the first version of the project.
rem DELETES the old files that the new version replaced. No backup is kept.
setlocal
cd /d "%~dp0"

if not exist "app\llm.py" (
    echo app\llm.py not found. Extract the zip into the project folder first.
    exit /b 1
)

set "FAILED="
for %%D in (api appointments db deid graph llm models) do (
    if exist "app\%%D\" rmdir /s /q "app\%%D"
    if exist "app\%%D\" set "FAILED=1"
)
for %%F in (
    app\rag\chroma_store.py
    tests\test_routing_policy.py tests\test_scheduler.py tests\test_schemas.py
) do (
    if exist "%%F" del /f /q "%%F"
    if exist "%%F" set "FAILED=1"
)

if defined FAILED (
    echo Some old files are in use. Close the backend, the screens and your editor, then run this again.
    exit /b 1
)
echo Old files removed. The project now has only the new version.
