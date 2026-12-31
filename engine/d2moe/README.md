# D2MoE C++ Sparse FFN Reference Kernels

Reference AVX-512 CPU sparse FFN kernels from [`kotl1n/D2MoE`](https://github.com/kotl1n/D2MoE):

- `neuronffn.cpp` — per-neuron dynamic `upfirst` INT8/INT2 sparse SwiGLU FFN kernel (`2.20×` faster than dense FP16 at 35% active neurons on AVX-512 4T)
- `blockffn.cpp` — block-level sparse FFN kernel
- `bench.sh` — standalone microbenchmark harness
