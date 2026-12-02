@echo off
rem rocm-compat hipcc shim: forward every argument unchanged to hipcc_compat.py.
rem %* is passed raw, so args containing '=' are not re-split by cmd.
rem Override the interpreter with HIPCC_COMPAT_PYTHON if python lives elsewhere.
setlocal
if "%HIPCC_COMPAT_PYTHON%"=="" set "HIPCC_COMPAT_PYTHON=C:\Users\Liu\AppData\Local\Programs\Python\Python311\python.exe"
"%HIPCC_COMPAT_PYTHON%" "%~dp0hipcc_compat.py" %*
exit /b %ERRORLEVEL%
