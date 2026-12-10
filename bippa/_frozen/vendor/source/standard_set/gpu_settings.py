"""Kernel selection for the logarithmic-dual Phase I algorithms."""
from settings import settings

def kernel_options(method,gpu,finite,host_kind):
    if not gpu:return dict(cpu_anchor_unique23=True)
    assert host_kind in ('gpu_b','gpu_a')
    return dict(bounded_cached23=bool(finite),implicit_project23=True,
        implicit_hvp23=method=='M2',vector_block=128 if finite and host_kind=='gpu_a' else 512)

def kernel_settings(method,gpu,finite,host_kind):
    opts=settings(method,gpu,6);opts.update(kernel_options(method,gpu,finite,host_kind))
    return opts
