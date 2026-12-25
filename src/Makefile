# Prepare default environment variable for compilation
CUDA_HOME ?= /usr/local/cuda

DETECTED_ARCH := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. \r')
ifeq ($(strip $(DETECTED_ARCH)),)
DETECTED_ARCH := 80
endif
CUDA_COMPUTE_CAPABILITY ?= sm_$(DETECTED_ARCH)

# Python-related variables
PYTHON_INC := $(shell python3-config --includes)
PYTHON_TAIL := $(shell python3-config --extension-suffix)
PYBIND_INC := $(shell python3 -m pybind11 --includes)

# Compiler and compiler flags
NVCC=nvcc
NVCCFLAGS=-Xcompiler -fPIC -std=c++17 -use_fast_math -O3 -arch=$(CUDA_COMPUTE_CAPABILITY)

CC=g++
PYFLAGS=-I. $(PYTHON_INC) $(PYBIND_INC) 
CUDA_RUNTIME=-I$(CUDA_HOME)/include/ -L$(CUDA_HOME)/lib64/ -lcudart


gpuutils: gpuutils.cu gpuutils.cuh
		$(NVCC) $(NVCCFLAGS) $(CUDA_RUNTIME) -c gpuutils.cu -o gpuutils.o

marching_observers: marching_observers.cu  marching_observers.cuh gpuutils
		$(NVCC) -dc $(NVCCFLAGS) $(CUDA_RUNTIME) -o marching_observers.o  marching_observers.cu
		$(NVCC) -dlink -arch=$(CUDA_COMPUTE_CAPABILITY) -o marching_observers_link.o marching_observers.o -Xcompiler -fPIC

voxelize: voxelize.cu voxelize.cuh gpuutils
		$(NVCC) -dc $(NVCCFLAGS) $(CUDA_RUNTIME) -o voxelize.o voxelize.cu
		$(NVCC) -dlink -arch=$(CUDA_COMPUTE_CAPABILITY) -o voxelize_link.so voxelize.o -Xcompiler -fPIC


all_actions: voxelize marching_observers
		$(CC) $(PYFLAGS) -shared -fPIC -o all_actions.so actions_py.cpp marching_observers_link.o gpuutils.o marching_observers.o voxelize_link.so voxelize.o $(CUDA_RUNTIME)
		# python3 /MieT5/Nearl/src/test_actions.py

# CUDA-free on purpose: every feature needs these, not just GPU ones.
host_actions: host_actions.cpp query_workers.h
		$(CC) $(PYFLAGS) -O3 -std=c++17 -shared -fPIC -pthread -o host_actions.so host_actions.cpp

test_gpu: testgpu_template.cu
		$(NVCC) $(NVCCFLAGS) -o a.out testgpu_template.cu

clean: 
		rm -f *.o *.so

# Optional Linux build using the Python binding's own Open Babel installation.
.PHONY: chem_actions
chem_actions: chem_actions.cpp chem_build.py
	@set -e; config="$$(python3 chem_build.py)"; \
	root="$$(echo "$$config" | head -n1)"; abi="$$(echo "$$config" | tail -n1)"; \
	echo "Open Babel root $$root, libstdc++ ABI $$abi"; \
	$(CC) $(PYFLAGS) -O3 -std=c++17 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=$$abi \
	    -I"$$root/include/openbabel3" $< -o $@.so \
	    -L"$$root/lib" -Wl,-rpath,"$$root/lib" -lopenbabel
