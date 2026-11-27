# make            all four versions in bin/
# make CILKCC=... the OpenCilk clang, if it is not found below
CC      ?= gcc
CILKCC  ?= $(firstword $(wildcard /opt/opencilk-3.0.0/bin/clang $(HOME)/.local/opt/opencilk-3.0.0/bin/clang) clang)
# -ffp-contract=off: no fused multiply-add, so gcc and clang give the same bits
CFLAGS  ?= -O3 -march=native -ffp-contract=off -Wall -Wextra -std=gnu11
MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)

COMMON := src/main.c src/kernels.c starter/data.c
DEPS   := $(COMMON) src/tsne.h starter/data.h

all: bin/tsne_seq bin/tsne_pthreads bin/tsne_openmp bin/tsne_cilk

bin/tsne_seq: $(DEPS) src/seq.c
	@mkdir -p bin
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ $(COMMON) src/seq.c $(MATIO_LIBS) -lm

bin/tsne_pthreads: $(DEPS) src/pthreads.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -pthread $(MATIO_CFLAGS) -o $@ $(COMMON) src/pthreads.c $(MATIO_LIBS) -lm

bin/tsne_openmp: $(DEPS) src/openmp.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -fopenmp $(MATIO_CFLAGS) -o $@ $(COMMON) src/openmp.c $(MATIO_LIBS) -lm

bin/tsne_cilk: $(DEPS) src/cilk.c
	@mkdir -p bin
	$(CILKCC) $(CFLAGS) -fopencilk $(MATIO_CFLAGS) -o $@ $(COMMON) src/cilk.c $(MATIO_LIBS) -lm

versions:
	@$(CC) --version | head -1; $(CILKCC) --version | head -1; echo "CFLAGS = $(CFLAGS)"

clean:
	rm -rf bin
.PHONY: all clean versions
