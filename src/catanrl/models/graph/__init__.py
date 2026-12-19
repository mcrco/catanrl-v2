"""The graph network and its CUDA kernels.

* :mod:`~catanrl.models.graph.model`: the network (trunk, layers, heads);
* :mod:`~catanrl.models.graph.sparse`: message passing over neighbour tables, with the training
  kernels (``train_kernels.cu``: forward and hand-written backward);
* :mod:`~catanrl.models.graph.kernels`: the fused inference forward for search (``kernels.cu``:
  ``fused`` and ``fused16``), and the loader of the training kernels;
* :mod:`~catanrl.models.graph.fast`: ``fast16``, the half-precision forward of a PPO rollout's
  own rows (``fast_kernels.cu``).
"""
