@echo off
echo ============================================================
echo  NL2SQL Playground Launcher
echo  University of Allahabad - MCA Term 2 Project
echo ============================================================
echo.

set "PROJECT_DIR=%~dp0"
set "VENV_PYTHON=%PROJECT_DIR%nl2sql\Scripts\python.exe"
set "MANAGE_PY=%PROJECT_DIR%premsql\playground\backend\manage.py"
set "MAIN_PY=%PROJECT_DIR%premsql\playground\frontend\main.py"
set "AGENT_PY=%PROJECT_DIR%start_agent.py"

echo [1/3] Starting Django Backend API (port 8000)...
start "NL2SQL - Django Backend" cmd /k "cd /d "%PROJECT_DIR%" && set PYTHONPATH=%PROJECT_DIR% && "%VENV_PYTHON%" "%MANAGE_PY%" runserver"

echo Waiting for Django to start...
timeout /t 5 /nobreak > nul

echo [2/3] Starting Streamlit Playground UI (port 8501)...
start "NL2SQL - Streamlit UI" cmd /k "cd /d "%PROJECT_DIR%" && set PYTHONPATH=%PROJECT_DIR% && "%VENV_PYTHON%" -m streamlit run "%MAIN_PY%" --server.maxUploadSize=500"

echo Waiting for Streamlit to start...
timeout /t 5 /nobreak > nul

echo [3/3] Starting Agent Server (port 8100)...
start "NL2SQL - Agent Server" cmd /k "cd /d "%PROJECT_DIR%" && set PYTHONPATH=%PROJECT_DIR% && "%VENV_PYTHON%" "%AGENT_PY%""

echo.
echo ============================================================
echo  All services starting in separate windows!
echo.
echo  Playground UI  : http://localhost:8501
echo  Django API     : http://localhost:8000
echo  Agent Server   : http://localhost:8100
echo.
echo  In the Playground UI:
echo    1. Click "Register New Session"
echo    2. Enter URL: http://localhost:8100
echo    3. Start chatting with your database!
echo.
echo  Sample questions to ask:
echo    /query Show me all students with CGPA above 8.5
echo    /query Which course has the most enrollments?
echo    /query List all professors in Computer Science
echo    /analyse What are the grade distributions?
echo    /plot Create a bar chart of students per department
echo ============================================================
echo.
pause
