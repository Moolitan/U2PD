# Multi-node U2PD on one U55C

This configuration uses two nodes on the same FPGA. Each node runs MP,
MHA and LRG in one SLR. Both nodes process the same sequence through
all 24 layers of GPT-2 (345M).

| Node | Placement | Attention heads | HBM channels |
| --- | --- | --- | --- |
| 0 | SLR0 | 0–7 | 0–13 |
| 1 | SLR1 | 8–15 | 16–29 |

Each MP computes half the output rows of the attention and feed-forward
projections. The two MPs exchange context blocks before the output projection.
The LRG kernels exchange residual and GELU blocks so each node has the full
input for the next projection. [link.ini](link.ini) defines the six compute
units, memory ports and stream connections.

## Build and run

Follow the [environment setup](../README.md#build-and-run) and start in
`multi_node/`. The final command loads the hardware image on device 0.

```bash
bash build.sh xo
bash build.sh xclbin
cd host
make
./host_u2pd_multi
```

`bash build.sh all` compiles the three kernels and links two instances of
each. The image is `_build/u2pd_multi.xclbin`. The host warms up at position 0,
then times 768 prefill and 256 decode tokens with zero-filled buffers.

For a shorter run, pass the image path and both sequence lengths from
`host/`. The counts must be positive and total at most 1,024.

```bash
./host_u2pd_multi ../_build/u2pd_multi.xclbin 1 1
```

## Emulation and diagnostics

From `multi_node/`, run one token in each mode. A successful run prints
`All six CUs completed`.

```bash
(cd sw_emu && bash build.sh run)
(cd hw_emu && bash build.sh run)
```

To isolate launch failures, run the following checks from `host/` with
the hardware image built. They exercise the MP and LRG load paths only.
After a timeout, confirm the device is idle before retrying.

```bash
U2PD_LAUNCH_SMOKE=lrg0 ./host_u2pd_multi
U2PD_LAUNCH_SMOKE=mp0 ./host_u2pd_multi
U2PD_LAUNCH_SMOKE=1 ./host_u2pd_multi
```

## Weight layout

Each node uses eight 18 MiB weight banks and four 6 MiB KV banks.
From `host/`, `./repack_qkv_weights input.bin output.bin` reorders QKV
rows in one 18 MiB bank already partitioned by node. Use a new output file.
The timing benchmark runs independently of this converter.
