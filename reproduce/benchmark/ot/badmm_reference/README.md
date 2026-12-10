# BADMM reference implementation

This frozen snapshot of [hou2026otbadmm] provides BADMM and BADMM-2D for
Table 5 of the BIPPA paper.

- `cpu/guarded/UnifiedSolver.jl` loads the CPU solver and the structured
  backend. `cpu/structured_lowmem/sources.toml` records the checksums of
  the structured backend dependencies.
- `cpu_accel/step_vml_mask.jl` and `cpu_accel/screen_contiguous.jl` provide
  the MKL exponential update and contiguous screening for general-cost CPU BADMM.
- `gpu/FormalGPU.jl` loads the general-cost and structured CUDA backends.
  `gpu/native/dual_cub.cu` is the source for the bundled `dual_cub.ptx`.

The entry points are the `worker_cpu.jl`, `worker_struct_cpu.jl`,
`worker_gpu.jl`, `worker_gpu_a11.jl`, and `worker_struct_gpu.jl` scripts in
the [parent directory](../).

Copyright Di Hou and Kim-Chuan Toh. The [MIT license](../../../../LICENSE)
of this repository applies.

[hou2026otbadmm]: ../../../../results/source/references.bib
