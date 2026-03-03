# Makefile for test_alltoallv_pthread.cu
# Run from this directory: make
#
# If ncclAlltoAllv is undefined, set NCCL_EXTRA_INC to a dir containing nccl.h
# that declares it, e.g.: make NCCL_EXTRA_INC=/path/to/headers
# Or point to source include: make NCCL_EXTRA_INC=../../include

CUDA_HOME ?= /usr/local/cuda
NCCL_HOME ?= ../..
# Extra include dir (searched first); use when build/include nccl.h lacks ncclAlltoAllv
NCCL_EXTRA_INC ?=

NVCC = $(CUDA_HOME)/bin/nvcc
CXXFLAGS = $(if $(NCCL_EXTRA_INC),-I$(NCCL_EXTRA_INC) )-I$(NCCL_HOME)/build/include -I$(NCCL_HOME)/include -I$(CUDA_HOME)/include
LDFLAGS = -L$(NCCL_HOME)/build/lib -L$(CUDA_HOME)/lib64
LIBS = -lnccl -lcudart -lpthread

TARGET = test_alltoallv_pthread

all: $(TARGET)

$(TARGET): test_alltoallv_pthread.cu
	$(NVCC) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(LIBS)

run: $(TARGET)
	LD_LIBRARY_PATH=$(NCCL_HOME)/build/lib:$(CUDA_HOME)/lib64:$$LD_LIBRARY_PATH ./$(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all run clean
