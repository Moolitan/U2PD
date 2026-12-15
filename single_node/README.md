# U2PD on a single node

All three kernels run in SLR0 of one Alveo U55C. The matrix kernel reads
eight weight banks and streams Q, K and V in head order. Each attention
channel assigns even and odd heads to separate softmax lanes. A FIFO holds
one head of scores per lane so the merge can restore head order.

[link.ini](link.ini) maps the weight banks to HBM 0–7 and the KV cache to
HBM 9–12. MP and LRG use HBM 8 and 13 for host transfers.

## Build and run

Follow the [environment setup](../README.md#build-and-run) and start in
`single_node/`. The final command loads the hardware image on device 0.

```bash
bash build.sh xo
bash build.sh xclbin
cd host
make
./host_u2pd_single
```

`bash build.sh all` runs both build steps. The image is
`_build/u2pd_single.xclbin`. The host warms up at sequence position 0,
then times 768 prefill and 256 decode tokens with zero-filled buffers.

To change the sequence lengths, pass the image path and both counts from
`host/`. The counts must be positive and total at most 1,024.

```bash
./host_u2pd_single ../_build/u2pd_single.xclbin 1 1
```

## Emulation

From `single_node/`, run one token in each mode. A successful run prints
`All three kernels completed`. Hardware emulation disables waveform logging
by default to avoid an xsim initialization failure seen with Vitis 2024.1.

```bash
(cd sw_emu && bash build.sh run)
(cd hw_emu && bash build.sh run)
```

To check the MP and LRG load paths separately, run `make launch_smoke`
and `./launch_smoke` from `host/` after building the hardware image.
This diagnostic skips MHA and the inter-kernel streams.

## Weight layout

Each weight bank holds 36 MiB across 24 layers. From `host/`,
`./repack_qkv_weights input.bin output.bin` converts one prepacked
bank from projection order to per-head QKV order. Use a new output file.
The timing benchmark runs independently of this converter.
