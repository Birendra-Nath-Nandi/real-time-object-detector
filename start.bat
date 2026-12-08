@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM ---------------------------------------------------------------------
REM  Real-Time Object Detector - launcher
REM
REM  Double-click this file, or call it with a shortcut command:
REM     start.bat verify        tests + a headless run - no camera needed
REM     start.bat camera        live webcam detection
REM     start.bat video FILE    run on a video file
REM     start.bat image FILE    annotate one image
REM     start.bat batch DIR     annotate a whole folder, write detections.csv
REM     start.bat synthetic     moving shapes with known boxes
REM     start.bat benchmark     measure this machine
REM     start.bat camera-check  find out which camera index works
REM     start.bat test          run the test suite
REM     start.bat setup         (re)install dependencies
REM ---------------------------------------------------------------------

cd /d "%~dp0"
title Real-Time Object Detector
set "PY=%~dp0venv\Scripts\python.exe"
set "INTERACTIVE=0"
set "EXPLICIT_SETUP=0"
set "RC=0"

REM ---------------- dependency check / first-time setup ----------------
if not exist "%PY%" goto setup
goto dispatch

:setup
echo.
where python >nul 2>&1
if errorlevel 1 goto no_python
if exist "%PY%" goto install_deps
echo [setup] Creating the virtual environment...
python -m venv venv
if not exist "%PY%" goto venv_failed

:install_deps
echo [setup] Installing dependencies. The first time takes a few minutes;
echo         PyTorch alone is a few hundred megabytes.
"%PY%" -m pip install --upgrade pip --quiet
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto pip_failed
echo [setup] Done.
echo.
if "%EXPLICIT_SETUP%"=="1" goto setup_finished
goto dispatch

:setup_finished
set "RC=0"
goto after_action

:no_python
echo.
echo [error] Python was not found on your PATH.
echo         Install Python 3.10 or newer from https://www.python.org/downloads/
echo         and tick "Add python.exe to PATH" during setup.
goto fail

:venv_failed
echo.
echo [error] Could not create the virtual environment in .\venv
goto fail

:pip_failed
echo.
echo [error] Installing dependencies failed. Check your internet connection.
goto fail

REM ---------------- command-line shortcuts ----------------
:dispatch
if /i "%~1"=="verify"       goto verify
if /i "%~1"=="camera"       goto live
if /i "%~1"=="live"         goto live
if /i "%~1"=="video"        goto video
if /i "%~1"=="image"        goto image
if /i "%~1"=="batch"        goto batch
if /i "%~1"=="synthetic"    goto synthetic
if /i "%~1"=="benchmark"    goto benchmark
if /i "%~1"=="camera-check" goto cameracheck
if /i "%~1"=="test"         goto tests
if /i "%~1"=="setup"        goto explicit_setup
if /i "%~1"=="readme"       goto readme
if /i "%~1"=="help"         goto usage
if not "%~1"=="" goto usage
goto menu

:explicit_setup
set "EXPLICIT_SETUP=1"
goto setup

REM ---------------- main menu ----------------
:menu
set "INTERACTIVE=1"
cls
echo ============================================================
echo    REAL-TIME OBJECT DETECTOR
echo ============================================================
echo.
echo    1. Live webcam detection
echo    2. Run on a video file
echo    3. Synthetic demo (no camera, no model download)
echo    4. Annotate an image or folder
echo    5. Benchmark this machine
echo    6. Which camera index works?
echo    7. Run the tests
echo    8. Open the README
echo    0. Exit
echo.
echo   Press q in the detection window to stop.
echo.
set "choice="
set /p "choice=Choose an option: "
echo.
if "%choice%"=="1" goto live
if "%choice%"=="2" goto video
if "%choice%"=="3" goto synthetic
if "%choice%"=="4" goto image
if "%choice%"=="5" goto benchmark
if "%choice%"=="6" goto cameracheck
if "%choice%"=="7" goto tests
if "%choice%"=="8" goto readme
if "%choice%"=="0" goto done
goto menu

:usage
echo Usage: start.bat [verify^|camera^|video FILE^|image FILE^|batch DIR^|synthetic^|benchmark^|camera-check^|test^|setup]
echo.
echo   No argument opens the interactive menu.
echo   Anything after the command is passed through, e.g.
echo     start.bat camera --every 2 --conf 0.4
echo     start.bat video clips\street.mp4 --save output\street.mp4
echo     start.bat benchmark --sizes 640 --runs 50
exit /b 2

REM ---------------- actions ----------------
:verify
if /i "%~1"=="verify" shift
cls
echo [1/2] Running the test suite.
echo.
"%PY%" -m pytest -q
if errorlevel 1 goto verify_failed
echo.
echo [2/2] Running 200 synthetic frames with no window and no camera.
echo.
"%PY%" -m src.demo --synthetic --no-window --max-frames 200
if errorlevel 1 goto verify_failed
echo.
echo [ok] Everything works. Start the webcam with:  start.bat camera
set "RC=0"
goto after_action

:verify_failed
set "RC=1"
goto after_action

:live
if /i "%~1"=="camera" shift
if /i "%~1"=="live" shift
cls
echo Opening the webcam. The first run downloads the model (about 6 MB).
echo   Keys:  q quit   f fullscreen   m mirror   c confidences
echo          l legend   s screenshot   h hide this help
echo.
"%PY%" -m src.demo %1 %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%errorlevel%"
if "%RC%"=="0" goto after_action
echo.
echo [hint] Could not open the camera. Try:
echo          start.bat camera-check      find the right index
echo          start.bat synthetic         prove the pipeline without a camera
goto after_action

:video
if /i "%~1"=="video" shift
if "%~1"=="" goto ask_video
"%PY%" -m src.demo --video "%~1" --no-mirror %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%errorlevel%"
goto after_action
:ask_video
echo.
set "videopath="
set /p "videopath=Path to the video file (or press Enter to cancel): "
if "%videopath%"=="" goto menu
"%PY%" -m src.demo --video "%videopath%" --no-mirror
set "RC=%errorlevel%"
goto after_action

:image
if /i "%~1"=="image" shift
if "%~1"=="" goto ask_image
"%PY%" -m src.image "%~1" %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%errorlevel%"
goto after_action
:ask_image
echo.
set "imagepath="
set /p "imagepath=Path to an image or a folder (or press Enter to cancel): "
if "%imagepath%"=="" goto menu
"%PY%" -m src.image "%imagepath%"
set "RC=%errorlevel%"
goto after_action

:batch
if /i "%~1"=="batch" shift
if "%~1"=="" goto ask_batch
"%PY%" -m src.batch "%~1" output\batch %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%errorlevel%"
goto after_action
:ask_batch
echo.
set "batchpath="
set /p "batchpath=Folder of images (or press Enter to cancel): "
if "%batchpath%"=="" goto menu
"%PY%" -m src.batch "%batchpath%" output\batch
set "RC=%errorlevel%"
goto after_action

:synthetic
if /i "%~1"=="synthetic" shift
cls
echo Running the synthetic demo: moving shapes with known boxes.
echo This proves the drawing, the HUD and the recording work with no camera
echo and no model download. It does NOT detect anything real.
echo.
"%PY%" -m src.demo --synthetic --max-frames 600 --record output\synthetic_demo.mp4 --screenshot output\synthetic_demo.png %1 %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%errorlevel%"
goto after_action

:benchmark
if /i "%~1"=="benchmark" shift
cls
echo Measuring this machine. Takes about a minute.
echo.
"%PY%" -m src.benchmark %1 %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%errorlevel%"
goto after_action

:cameracheck
if /i "%~1"=="camera-check" shift
cls
echo Probing camera indexes 0-4 on each Windows backend. Takes a moment.
echo.
"%PY%" -m src.camera_check %1 %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%errorlevel%"
goto after_action

:tests
if /i "%~1"=="test" shift
cls
echo Running the test suite. Only the model tests need the weights;
echo everything else runs without a camera and without a download.
echo.
"%PY%" -m pytest -q
set "RC=%errorlevel%"
goto after_action

:readme
if exist "README.md" start "" README.md
if "%INTERACTIVE%"=="1" goto menu
exit /b 0

REM ---------------- return to menu / exit ----------------
:after_action
if not "%RC%"=="0" (
    echo.
    echo [exit code %RC%] Something went wrong - see the messages above.
)
echo.
if "%INTERACTIVE%"=="1" goto pause_menu
exit /b %RC%

:pause_menu
echo Press any key to return to the menu...
pause >nul
goto menu

:done
echo Bye.
endlocal
exit /b 0

:fail
echo.
pause
endlocal
exit /b 1
