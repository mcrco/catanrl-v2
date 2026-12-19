"""The seat-set graph network and its CUDA kernels.

* :mod:`~catanrl.models.seat.model`: the network (the graph network with the seats as a set);
* :mod:`~catanrl.models.seat.kernels`: its fused inference forward for search (``kernels.cu``,
  beside the graph network's kernels for everything the two share).
"""
