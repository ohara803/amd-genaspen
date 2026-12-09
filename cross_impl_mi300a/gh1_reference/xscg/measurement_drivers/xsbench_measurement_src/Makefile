TARGET = xsbench_power_driver
NVCC ?= nvcc
SOURCES = Main.cu Simulation.cu io.cu GridInit.cu Materials.cu XSutils.cu
CXXFLAGS = -O3 -std=c++17 -arch=sm_90 -Xcompiler -Wall
LDFLAGS = -lcudart -lm

all: $(TARGET)

$(TARGET): $(SOURCES) XSbench_header.h
	$(NVCC) $(CXXFLAGS) $(SOURCES) -o $@ $(LDFLAGS)

.PHONY: all
