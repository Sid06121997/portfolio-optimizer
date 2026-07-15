@echo off
REM Search GitHub for copies of this project by its unique watermark.
set "WATERMARK=PFOPT-SID-00B3A52CD9B34AD1"
echo ^>^> Watermark: %WATERMARK%
where gh >nul 2>nul
if %errorlevel%==0 (
    echo ^>^> Using GitHub CLI code search:
    gh search code "%WATERMARK%"
) else (
    echo ^>^> Open this URL to search GitHub:
    echo    https://github.com/search?q=%%22%WATERMARK%%%22^&type=code
)
