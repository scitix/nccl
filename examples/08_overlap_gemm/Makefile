#
# GEMM + NCCL AlltoAll/AlltoAllv overlap examples in this directory.
# Builds all matmul_*.cu cases; NCCL_HOME defaults to ../../build.
#

NCCL_HOME ?= $(abspath ../../build)
NVCC_GENCODE ?= -gencode=arch=compute_90,code=sm_90

include ../../makefiles/common.mk
include ../../makefiles/examples.mk

# All matmul_*.cu in this dir: executable name = basename without .cu
MATMUL_SRCS = matmul_all2all_overlap.cu matmul_all2all_sequential.cu \
	matmul_membound_all2all_overlap.cu matmul_membound_all2allv_overlap.cu \
	matmul_compbound_all2all_overlap.cu matmul_compbound_all2allv_overlap.cu
MATMUL_TARGETS = $(MATMUL_SRCS:.cu=)

# nvcc does not accept -Wl,-rpath; use -Xlinker
LDFLAGS := -lcudart -lnccl -lcublasLt -lcublas -lpthread -Xlinker -rpath -Xlinker $(NCCL_HOME)/lib

all: $(MATMUL_TARGETS)

$(MATMUL_TARGETS): %: %.cu
	$(NVCC) $(NVCUFLAGS) $(INCLUDES) -o $@ $< $(LIBRARIES) $(LDFLAGS)
	@echo "Built $@"

clean:
	rm -f $(MATMUL_TARGETS)

.PHONY: all clean
