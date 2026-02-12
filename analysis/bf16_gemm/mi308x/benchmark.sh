make TARGET=tk_kernel SRC=kernel_1024.cpp
python3 test_python.py 1024  mi308x_bf16_gemm.json

make TARGET=tk_kernel SRC=kernel_2048.cpp
python3 test_python.py 2048 mi308x_bf16_gemm.json

make TARGET=tk_kernel SRC=kernel_4096.cpp
python3 test_python.py 4096 mi308x_bf16_gemm.json

make TARGET=tk_kernel SRC=kernel_8192.cpp
python3 test_python.py 8192 mi308x_bf16_gemm.json

make TARGET=tk_kernel SRC=kernel_16384.cpp
python3 test_python.py 16384 mi308x_bf16_gemm.json
