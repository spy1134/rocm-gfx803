# gate/bringup: does the ROCm 10.2 runtime run a gfx803 card

Small checks that a gfx803 card (RX 460 to RX 590) works on the ROCm 10.2
runtime with the ROCR patches in `patches/rocr/`. They need the card; they do
not need PyTorch or any math library.

| Program | What it checks |
| --- | --- |
| `rocminfo` (from the image) | the card is an HSA agent of type `KERNEL_DISPATCH` |
| `vadd.hip` | a HIP kernel built with `hipcc --offload-arch=gfx803` adds two arrays; the host checks every element. With an argument N it launches N times over 64K elements and checks each launch before the next; every launch adds its own iteration number, so a stale or skipped launch fails |
| `vadd.hip`, single launch | CLR's queue log (`AMD_LOG_LEVEL=3 AMD_LOG_MASK=16`) shows each HIP queue created at 16384 packets, the size CLR asks for; CLR halves its request each time the runtime refuses one, so a smaller size here means queue creation failed |
| `hsa_vadd.cpp` + `vadd_kernel.cl` | the same add through HSA alone, without the HIP runtime: loads a gfx803 code object, writes its own dispatch packets on a 16384-packet queue, copies with the runtime's copy kernels, and checks every element after each dispatch (1 dispatch over 16M elements, or N over 64K). It tests the ROCR layer when CLR cannot open the device |
| `notex.hip` | gfx803 has no image support on this runtime: `hipMallocArray` and `hipCreateTextureObject` must return an error status, not crash or hang, and a kernel must still run afterwards. It also prints the texture limits `hipGetDeviceProperties` reports |
| `hsa_queue_probe.cpp` | through HSA directly: creates queues of every power-of-two size from 64 packets to the agent's limit (capped at 131072), then fills queues of 64, 128 and 1024 packets exactly to capacity before a single doorbell, twice round the ring, and waits up to 10 s for all of it to complete |

The full-ring fill is the case where a GFX7/8 ring that is not mapped twice
looks empty to the command processor: on such a ring the packets are never
read and the wait times out.

## Running

From the repository root, with the image built
(`docker build -t rocm-gfx803:rocm10.2-a1 -f Dockerfile .`):

```
tools/gate/bringup/gate.sh rocm-gfx803:rocm10.2-a1 /path/to/out
```

`gate.sh` compiles the programs once in a container without the card, then
runs rocminfo, the HSA vector add (1, 100, 10,000 dispatches), the queue probe,
then the HIP vector add (1, 100, 10,000 launches) and the image check,
each in a fresh container with a timeout, and reads the kernel log
(`journalctl -k`) after each step. It stops at the first failure and at any
amdgpu or KFD message that mentions a fault, reset, eviction or timeout. By
default it does all of that twice. Results go to `/path/to/out/summary.txt`,
with one log per step next to it.

Set `GPU_LOCK=/path/to/lockfile` to make every GPU step wait for and hold a
`flock` on that file, so it never shares the card with another job that uses
the same lock.

The card may drive the display. These checks use a few MiB of VRAM, but a
runtime bug can still hang the GPU; run them with nothing important open.

`spike.sh` is what runs inside the container; it can be called by hand:

```
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
    -v "$PWD/tools/gate/bringup:/spike:ro" -v /tmp/a1:/out rocm-gfx803:rocm10.2-a1 \
    sh -c 'sh /spike/spike.sh build /out/bin && sh /spike/spike.sh vadd /out/bin 100'
```
