NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
CXXFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra,-fopenmp

all: phreeqc_gpu

phreeqc_gpu: phreeqc_gpu.cu
	$(NVCC) $(CXXFLAGS) phreeqc_gpu.cu -o phreeqc_gpu

clean:
	rm -f phreeqc_gpu *.bin
