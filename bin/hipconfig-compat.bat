@echo off
rem rocm-compat hipconfig shim.
rem 5.7's hipconfig.bat is a perl script; without perl the version/platform probes
rem come back empty and PyTorch silently turns USE_ROCM off. HIPCC's obj.cmake
rem also asks for --platform/--compiler/--runtime on every compile, so answer with
rem constants instead of flooding the log with perl errors.
set "A=%~1"
set "ROOT=%HIP_PATH%"
if "%ROOT%"=="" set "ROOT=C:/rocm57"
if /i "%A%"=="--platform" echo amd& exit /b 0
if /i "%A%"=="--compiler" echo clang& exit /b 0
if /i "%A%"=="--runtime" echo rocclr& exit /b 0
if /i "%A%"=="--version" echo 5.7.32000-193a0b56e& exit /b 0
if /i "%A%"=="--path" echo %ROOT%& exit /b 0
if /i "%A%"=="--rocmpath" echo %ROOT%& exit /b 0
exit /b 0
