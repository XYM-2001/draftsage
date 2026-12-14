@echo off
setlocal enabledelayedexpansion

REM ===========================================================================
REM DraftSage One-Click Launcher (Windows)
REM - Double-click this file in File Explorer — zero venv activation needed!
REM - First run automatically creates .venv, installs backend, builds UI
REM - Automatically opens http://127.0.0.1:8765 in your default browser
REM ===========================================================================

cd /d "%~dp0"
set "ROOT_DIR=%~dp0"
set "VENV_DIR=%ROOT_DIR%.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "STAMP_FILE=%VENV_DIR%\.draftsage_ready"

set "SETUP_ONLY=0"
set "REINSTALL=0"
set "CLI_ARGS="

for %%A in (%*) do (
    if /I "%%~A"=="--setup-only" (
        set "SETUP_ONLY=1"
    ) else if /I "%%~A"=="--reinstall" (
        set "REINSTALL=1"
    ) else (
        set "CLI_ARGS=!CLI_ARGS! %%A"
    )
)

set "NEED_SETUP=0"
if "%REINSTALL%"=="1" set "NEED_SETUP=1"
if not exist "%VENV_PY%" set "NEED_SETUP=1"
if not exist "%STAMP_FILE%" set "NEED_SETUP=1"

if "%NEED_SETUP%"=="1" (
    echo.
    echo   [DraftSage] First-time setup — configuring isolated Python environment...

    set "SYS_PY="
    where py >nul 2>nul && (
        py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
        if not errorlevel 1 set "SYS_PY=py -3"
    )
    if not defined SYS_PY (
        where python >nul 2>nul && (
            python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
            if not errorlevel 1 set "SYS_PY=python"
        )
    )
    if not defined SYS_PY (
        echo.
        echo   ERROR: Python 3.11 or newer was not found on your PATH.
        echo   Download Python 3.11+ from https://www.python.org/downloads/
        echo   Make sure to check "Add Python to PATH" during installation, then double-click start.bat again.
        echo.
        pause
        exit /b 1
    )

    if not exist "%VENV_PY%" (
        echo   -^> Creating local environment ^(.venv^)...
        !SYS_PY! -m venv "%VENV_DIR%"
        if errorlevel 1 (
            echo   ERROR: Failed to create virtual environment.
            pause
            exit /b 1
        )
    )

    echo   -^> Installing DraftSage Python packages...
    "%VENV_PY%" -m pip install --upgrade pip --quiet
    "%VENV_PY%" -m pip install -e .
    if errorlevel 1 (
        echo   ERROR: Failed to install Python dependencies.
        pause
        exit /b 1
    )

    echo ready>"%STAMP_FILE%"
)

if "%REINSTALL%"=="1" goto :build_ui
if not exist "%ROOT_DIR%frontend\dist\index.html" goto :build_ui
goto :after_ui

:build_ui
where npm >nul 2>nul
if errorlevel 1 (
    echo.
    echo   WARNING: Node.js / npm not found, so the web UI could not be built automatically.
    echo   Install Node.js 20+ from https://nodejs.org/ and run start.bat --reinstall.
    echo.
) else (
    echo   -^> Building DraftSage War-Room UI ^(frontend\dist^)...
    pushd "%ROOT_DIR%frontend"
    if not exist "node_modules" (
        call npm install
    )
    call npm run build
    popd
)

:after_ui
if not exist "%ROOT_DIR%.env" (
    if exist "%ROOT_DIR%.env.example" (
        copy /Y "%ROOT_DIR%.env.example" "%ROOT_DIR%.env" >nul
    )
)

if "%SETUP_ONLY%"=="1" (
    echo.
    echo   [DraftSage] Setup complete! Double-click start.bat anytime to launch.
    echo.
    pause
    exit /b 0
)

"%VENV_PY%" -m draftsage.cli %CLI_ARGS%
if errorlevel 1 (
    echo.
    echo   DraftSage stopped with an error. Press any key to close.
    pause
)
