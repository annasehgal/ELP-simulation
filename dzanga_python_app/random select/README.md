# Random selection within a scan

Aaron Robinson’s [shuffle experiment](https://github.com/aaronrobinsona/ELP-simulation/commit/8719eb67e5459d2bcfe4699459856cb9592e3cac) on the [ranger-shuffle branch](https://github.com/aaronrobinsona/ELP-simulation/tree/ranger-shuffle) adds `--shuffle` to randomize the order of alerts arriving in the same scan.

This reference documents the approach for comparison with [FIFO](../FIFO/). The [aaron](aaron/) submodule pins the full repository at `8719eb6`. See [ranger_mod.py](https://github.com/aaronrobinsona/ELP-simulation/blob/8719eb67e5459d2bcfe4699459856cb9592e3cac/Dzanga_PPO_10_to_160/ranger_mod.py) for the implementation.
