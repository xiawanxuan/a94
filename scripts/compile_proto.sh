#!/usr/bin/env bash
set -e

echo "========================================"
echo " Spectrum Monitor - gRPC Proto Compiler"
echo "========================================"
echo ""

echo "Compiling spectrum.proto..."

python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. spectrum_monitor/protos/spectrum.proto

echo ""
echo "[OK] Proto compilation successful!"
echo "Generated files:"
echo "  - spectrum_monitor/protos/spectrum_pb2.py"
echo "  - spectrum_monitor/protos/spectrum_pb2_grpc.py"
echo ""

if [ ! -f "spectrum_monitor/protos/__init__.py" ]; then
    echo "# Auto-generated proto module" > spectrum_monitor/protos/__init__.py
    echo "from . import spectrum_pb2" >> spectrum_monitor/protos/__init__.py
    echo "from . import spectrum_pb2_grpc" >> spectrum_monitor/protos/__init__.py
    echo "[OK] Created __init__.py"
fi

echo ""
echo "Done!"
