@echo off
cd /d "%~dp0"
set PATH=%~dp0python;%~dp0python\Scripts;%~dp0python\Lib\site-packages\nvidia\cu13\bin\x86_64;%PATH%
"%~dp0python\python.exe" "%~dp0h3_prompt_generator.py"
pause
