@echo off
REM fmfd.cmd - Windows wrapper for bin/fmfd (POSIX shebang fallback)
REM Usage:  fmfd.cmd --version / fmfd.cmd --help / fmfd.cmd enroll --help
REM Behavior: transparently forwards all args to "python bin/fmfd".

setlocal

set "SCRIPT_DIR=%~dp0"
set "FMFD_SCRIPT=%SCRIPT_DIR%fmfd"

python "%FMFD_SCRIPT%" %*
set "EXIT_CODE=%ERRORLEVEL%"

endlocal & exit /b %EXIT_CODE%
