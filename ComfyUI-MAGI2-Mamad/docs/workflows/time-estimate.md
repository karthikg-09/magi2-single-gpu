# Know the time before you start

*MAGI-2 Home Time Estimate* shows how long a clip will take on your PC, and what would make it faster.

**File:** `magi2_home_time_estimate.json`

## Steps

1. Open the workflow. The node stands in front of the sampler and changes nothing on the way.
2. Press *Measure this PC*, once. It takes about 10 seconds, the first time longer.
3. Read the time per clip.

You can also add the node to any workflow without wires. It then finds the sampler by itself.

## Try other settings

Type another size, length, number of clips or amount of RAM into the node. The new time appears at once. Your workflow stays as it is until you press *Set in the workflow*.

*Clips at once* shows the time per clip for each number and marks the best. *Faster with* lists changes that would save time.

## How exact it is

In three test clips on two PCs that were not used to tune it, the estimate was at most 10% too short. Without the measurement of your PC it is a rough guess, and the node says so.

## Settings that matter

| Setting | Node | What it does |
|---|---|---|
| *Measure this PC* | *Time Estimate* | Reads from the SSD and computes on the card. Close other programs first |
| *Free card memory* and the other values of the PC | *Time Estimate* | Show the time on another PC |
| `keep_timings` | *Load Model*, advanced | Off: finished clips are not recorded, and the estimate learns nothing |

## What goes wrong most often

- **The first clip on a rented machine takes much longer** than estimated. Loading can be slow there.
- **"Measuring needs 6 GB of free RAM and … GB of free memory on the card."** Wait until ComfyUI is idle, or close other programs.
