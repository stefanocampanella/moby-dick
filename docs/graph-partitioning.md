# Partitioning the graphs

Two options of `[policy]` split the ocean into parts, each with the surroundings that its predictions depend on (the halo). They cannot be used together.

| | `devices_per_window = n` | `gradient_parts = n` |
|---|---|---|
| The parts run | at the same time, one per device | one after the other, on one device |
| Split | forward and backward pass | backward pass |
| For | faster updates, larger meshes | less memory on the devices there are |
| Time of an update | shorter | longer |

Both follow the halo partitioning of [X-MeshGraphNet](https://arxiv.org/abs/2411.17164). METIS cuts the finest mesh (`pymetis`), and the halo is traced, not
counted in hops (`mobydick.graphs.partition`): the edges are followed back from the grid nodes of a part through the decoder, the steps of the V-cycle and the
encoders. Counting 24 hops of 20 km would miss what comes through the 80 km mesh. Each autoregressive step is split on its own: a halo for a whole rollout
would cover most of the ocean. The results do not change but for rounding.

## The production model on an A100

20 and 80 km, `[8, 8, 8]`, two input days, 256 values per edge, one window of synthetic fields, one training step (2 Jan 2027, one node of Leonardo; GiB per device):

| Autoregressive steps | Devices per window | Gradient parts | Step inputs on the host | Device | Host | Time of an update |
|---|---|---|---|---|---|---|
| 1 | 1 | 1 | yes | 48.6 | 37.2 | 10.4 s |
| 1 | 1 | 2 | yes | 32.6 | 21.3 | 13.5 s |
| 1 | 1 | 4 | yes | 30.2 | 12.9 | 16.3 s |
| 1 | 2 | 1 | yes | 31.0 | 21.3 | 6.1 s |
| 1 | 2 | 1 | no | 53.2 | 0 | 4.4 s |
| 1 | 4 | 1 | yes | 20.9 | 12.9 | 4.0 s |
| 1 | 4 | 1 | no | 35.5 | 0 | 2.7 s |
| 6 | 1 | 1 | yes | 64.9 | 37.2 | does not fit |
| 6 | 1 | 2 | yes | 53.7 | 21.3 | not timed |
| 6 | 4 | 1 | no | 53.8 | 0 | at most 20 s |

- **Sharing windows avoids the offloading**, and with it the host memory and the slower steps: an update is 2.4 times faster on two devices and 3.9 on four, so the
  GPU time per window is 16 % lower with two and about the same with four, in spite of the halos. With offloading on both sides the gain is 1.7 and 2.6 times.
- Six autoregressive steps, which do not fit on one A100, fit on four that share a window, without offloading.
- **The gradient by parts** is for a model that fits no other way on the devices there are: two parts save 16 GiB on the device and 16 on the host for 30 % more time. Four
  save little more on the device, as what remains belongs to the whole graphs.
- With both options off nothing changes: same memory and time as before they were added.

These are times of one node. The same batch on shared windows needs more nodes, each with fewer windows to read.

## Parts of the production graphs

Graph store `hierarchy_20km_80km_coast_20km`, 1,085,892 and 130,117 vertices. The speed-up and the efficiency are those of the message passing of the largest part,
without communication:

| Parts | Step inputs of the largest (8 bits) | Speed-up | Efficiency |
|---|---|---|---|
| 1 | 34.9 GiB | 1 | |
| 2 | 18.3 GiB | 1.9 | 95 % |
| 4 | 10.5 GiB | 3.3 | 83 % |
| 8 | 6.4 GiB | 5.5 | 69 % |
| 16 | 4.5 GiB | 7.8 | 49 % |

The cut and the trace take 3 to 9 seconds at the start. On a mesh twice as fine, of 10 and 40 km (a stand-in of 4.19 M vertices, not a graph store), the step inputs would take
133 GiB, 37.6 with 4 parts and 21.4 with 8, at 88 and 78 % efficiency: the halos weigh less.

## Several devices per window

Each device of a group gets the whole fields, runs its part, and the outputs are added up over the group once per step of the model: the message passing steps
need no communication. Loss, rollouts and validation see whole fields. The processes whose devices form a group read the same windows
(`pipeline.process_group`). Groups are of consecutive devices, so a divisor of those of a node keeps them on one.

**The global batch is the devices over n, times `local_batch_size`.** For the same batch take n times the nodes.

Limits:

- Every process of a group reads and holds whole windows, and every device whole fields: with many channels and autoregressive steps these become the floor.
- `moby-dick evaluate` runs the whole graphs on each device: a mesh that needs several devices cannot be evaluated with it yet.
- The data position in a checkpoint belongs to a share of the windows: continue a run with the same `devices_per_window`.
- Beyond about 8 devices the halos cost too much; exchanging one ring of nodes at every message passing step would then be better.

## The gradient by parts

The forward pass runs on the whole graphs, so the predictions are the same to the last bit. The backward pass runs the model again on each part, in a
`lax.scan`, padded to the same size. Written as separate computations, even with optimization barriers between them, XLA ran them side by side on CPU and took
more memory than without parts. It costs one more forward pass and the halos.

Limits:

- Reverse mode and first derivatives only, as with `compress_step_inputs`.
- The saved input windows, the forward pass and the optimizer are not split.

## To be measured on a GH200

Memory and time of both options, and the time of the sum between devices of more than one node.
