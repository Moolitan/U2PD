# U2PD: Two-Level Pipelined Dataflow for LLM Inference on FPGA

HLS implementation of our **DATE 2027** paper. U2PD pipelines operations
within three fused kernels and streams blocks between them. For example,
attention can start on the first head while the matrix kernel computes
the remaining QKV projections.

Both designs target GPT-2 (345M) on **one AMD Alveo U55C**. A node consists
of a matrix processing kernel (MP), a multi-head attention kernel (MHA)
and a LayerNorm, residual and GELU kernel (LRG).

| Design | Placement | Compute units | Heads per node |
| --- | --- | ---: | ---: |
| [Single node](single_node/README.md) | SLR0 | 3 | 16 |
| [Multi-node](multi_node/README.md) | Two nodes on SLR0 and SLR1 | 6 | 8 |

## Build and run

Use Linux, Vitis 2024.1, XRT, GNU Make and a C++17 compiler. Both designs use
the `xilinx_u55c_gen3x16_xdma_3_202210_1` platform. Adjust the installation
paths below if needed.

```bash
export VITIS_INSTALL_PATH=/opt/Xilinx/Vitis/2024.1
export XRT_ROOT=/opt/xilinx/xrt
source "$XRT_ROOT/setup.sh"
```

From the repository root, build and run the single-node benchmark on device 0.

```bash
cd single_node
bash build.sh xo
bash build.sh xclbin
cd host
make
./host_u2pd_single
```

For the [two-node benchmark](multi_node/README.md), start in `multi_node/`
and run `./host_u2pd_multi` from its `host/` directory. Each design includes
one-token tests in `sw_emu/` and `hw_emu/`.

The hosts measure prefill and decode throughput with zero-filled buffers.
The supplied scales are placeholders. Trained weights and accuracy evaluation
are outside the scope of this benchmark.

## Citation

```bibtex
@inproceedings{wang2027u2pd,
  author    = {Shaohua Wang and Jiajun Wang and Tianze Wang and Qiang Cao and Hong Jiang and Jie Yao},
  title     = {{U2PD}: Two-Level Pipelined Dataflow for {LLM} Inference on {FPGA}},
  booktitle = {Design, Automation \& Test in Europe Conference \& Exhibition (DATE)},
  year      = {2027}
}
```

U2PD builds on [TeraFly](https://github.com/zjnyly/TeraFly) and LoopLynx.
See [NOTICE](NOTICE) for the upstream papers and attribution.
Licensed under [Apache 2.0](LICENSE).
