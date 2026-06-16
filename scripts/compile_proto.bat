@echo off
chcp 65001 >nul
echo ========================================
echo  Spectrum Monitor - gRPC Proto Compiler
echo ========================================
echo.

echo Compiling spectrum.proto...

python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. spectrum_monitor/protos/spectrum.proto

if %ERRORLEVEL% EQU 0 (
    echo.
    echo [OK] Proto compilation successful!
    echo Generated files:
    echo   - spectrum_monitor/protos/spectrum_pb2.py
    echo   - spectrum_monitor/protos/spectrum_pb2_grpc.py
    echo.
) else (
    echo.
    echo [ERROR] Proto compilation failed!
    echo Make sure grpcio-tools is installed:
    echo   pip install grpcio grpcio-tools
    echo.
    exit /b 1
)

echo Creating __init__.py for proto module...
if not exist "spectrum_monitor\protos\__init__.py" (
    echo # Auto-generated proto module > spectrum_monitor\protos\__init__.py
    echo from . import spectrum_pb2 >> spectrum_monitor\protos\__init__.py
    echo from . import spectrum_pb2_grpc >> spectrum_monitor\protos\__init__.py
    echo [OK] Created __init__.py
)

echo.
echo Done!
