# shard-sim

A crowd evacuation simulation split across several processes. The question it tests: **can you cut a simulated city into pieces, run each piece in its own process, and still get exactly the same answer as running it in one?**

## How it works

- The city is a grid of cells, cut into vertical strips. One worker process owns each strip.
- **Halo exchange:** people slow down in crowds, and a crowd can sit across a border. So each tick, neighbours swap the crowd counts for their edge columns.
- **Handoff:** when someone crosses a border, they move to the worker that owns the new strip.
- **Load balancing:** 70% of people start on the left, so equal strips give one worker most of the work. Every 10 ticks the borders move so each worker has a similar number of people.
- Positions are integers and never depend on the order people are processed, so runs can be compared exactly.

## Results

Median of 5 runs on a 2-core machine, 200,000 people, 100 ticks:

| Processes | Load balancing | Time | Imbalance (1.0 is perfect) |
| --- | --- | --- | --- |
| 1 | - | 2.30 s | 1.00 |
| 2 | off | 1.84 s | 1.65 |
| 2 | on | **1.10 s** | 1.01 |
| 4 | off | 1.64 s | 2.95 |
| 4 | on | 1.27 s | 1.03 |

- Every run ended in the same state (same SHA-256 hash of every person's position).
- With two processes, splitting alone was 1.25x faster. Adding load balancing made it 2.1x.
- Four processes were slower than two, because the machine only has two cores.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q
python shard_sim.py --people 200000 --ticks 100 --shards 1 2 4
```

## Limits

- Strips only, not a 2D split, so it stops scaling once strips get thin.
- Workers are processes on one machine. Running across machines would need sockets instead of pipes.
- If a worker crashes, the run stops. Saving state at each rebalance would be the next step.
- The movement model is simple (walk to the nearest exit, slow down in crowds) and isn't based on real evacuation data.

Built with AI coding tools.
