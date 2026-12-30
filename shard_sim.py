"""Crowd evacuation split across processes, checked against a single process.

The city is a grid of cells cut into vertical strips. Each strip is owned by one
worker process. Every tick a worker:
  1. swaps crowd counts for its edge columns with its neighbours (the "halo")
  2. moves its own people, slower where it is crowded
  3. hands people who crossed a border to the neighbour that now owns them
Positions are integers, so every run gives exactly the same answer.
"""
import argparse
import hashlib
import json
import time
from multiprocessing import Pipe, Process

import numpy as np

CELL = 1000      # one cell is 1000 position units
MAX_STEP = 600   # under one cell, so people only ever reach the next strip


def make_people(n, width, height, seed=0):
    """Rows of [id, x, y]. 70% start in a crowd on the left (e.g. a stadium)."""
    rng = np.random.default_rng(seed)
    crowd = int(n * 0.7)
    x = np.concatenate([rng.integers(0, width * CELL // 5, crowd),
                        rng.integers(0, width * CELL, n - crowd)])
    y = rng.integers(0, height * CELL, n)
    return np.stack([np.arange(n), x, y], axis=1).astype(np.int64)


def count_cells(people, lo, hi, height):
    grid = np.zeros((hi - lo, height), dtype=np.int64)
    np.add.at(grid, (people[:, 1] // CELL - lo, people[:, 2] // CELL), 1)
    return grid


def step(people, lo, hi, height, left, right, exits):
    """Move one strip's people by one tick. Returns (people still inside, number out)."""
    if len(people) == 0:
        return people, 0
    grid = np.vstack([left, count_cells(people, lo, hi, height), right])
    padded = np.pad(grid, ((0, 0), (1, 1)))
    near = sum(padded[1 + dx:padded.shape[0] - 1 + dx, 1 + dy:height + 1 + dy]
               for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    x, y = people[:, 1], people[:, 2]
    crowd = near[x // CELL - lo, y // CELL]
    speed = MAX_STEP * 20 // (20 + crowd)

    dist = np.abs(x[:, None] - exits[:, 0]) + np.abs(y[:, None] - exits[:, 1])
    goal = exits[np.argmin(dist, axis=1)]
    dx, dy = goal[:, 0] - x, goal[:, 1] - y
    move_x = np.minimum(np.abs(dx), speed)
    move_y = np.minimum(np.abs(dy), speed - move_x)
    moved = np.stack([people[:, 0], x + np.sign(dx) * move_x, y + np.sign(dy) * move_y], axis=1)
    out = (moved[:, 1] == goal[:, 0]) & (moved[:, 2] == goal[:, 1])
    return moved[~out], int(out.sum())


def state_hash(people):
    return hashlib.sha256(people[np.argsort(people[:, 0])].tobytes()).hexdigest()[:16]


def even_cuts(width, shards):
    return [width * i // shards for i in range(shards + 1)]


def balanced_cuts(column_counts, shards):
    """Move the borders so each strip holds a similar number of people."""
    width, total = len(column_counts), column_counts.sum()
    if total == 0:
        return even_cuts(width, shards)
    running = np.cumsum(column_counts)
    cuts = [0]
    for i in range(1, shards):
        cut = int(np.searchsorted(running, total * i / shards)) + 1
        cuts.append(min(max(cut, cuts[-1] + 1), width - (shards - i)))
    return cuts + [width]


def swap(conn, data, send_first):
    """Exchange data with a neighbour. One side sends first, so they can't deadlock."""
    if send_first:
        conn.send(data)
        return conn.recv()
    theirs = conn.recv()
    conn.send(data)
    return theirs


def worker(rank, people, cuts, width, height, exits, left, right, boss):
    empty = np.zeros((1, height), dtype=np.int64)
    first = rank % 2 == 0
    evacuated = 0
    while True:
        command, value = boss.recv()
        lo, hi = cuts[rank], cuts[rank + 1]
        if command == "run":
            most, busy = 0, 0.0
            for _ in range(value):
                most = max(most, len(people))
                t = time.process_time()
                edge = count_cells(people, lo, hi, height)
                busy += time.process_time() - t
                halo_left = swap(left, edge[:1], first) if left else empty
                halo_right = swap(right, edge[-1:], first) if right else empty
                t = time.process_time()
                people, out = step(people, lo, hi, height, halo_left, halo_right, exits)
                evacuated += out
                column = people[:, 1] // CELL
                go_left, go_right = people[column < lo], people[column >= hi]
                people = people[(column >= lo) & (column < hi)]
                busy += time.process_time() - t
                parts = [people]
                if left:
                    parts.append(swap(left, go_left, first))
                if right:
                    parts.append(swap(right, go_right, first))
                people = np.concatenate(parts)
            boss.send((len(people), evacuated, most, busy))
        elif command == "columns":
            boss.send(np.bincount(people[:, 1] // CELL, minlength=width))
        elif command == "recut":
            cuts = value
            column = people[:, 1] // CELL
            keep = (column >= cuts[rank]) & (column < cuts[rank + 1])
            boss.send(people[~keep])
            people = np.concatenate([people[keep], boss.recv()])
        else:
            boss.send(people)
            return


def simulate(people, width, height, exits, ticks, shards=1, rebalance_every=0):
    cuts = even_cuts(width, shards)
    links = [Pipe() for _ in range(shards - 1)]
    bosses, procs = [], []
    column = people[:, 1] // CELL
    for r in range(shards):
        mine, theirs = Pipe()
        own = people[(column >= cuts[r]) & (column < cuts[r + 1])]
        p = Process(target=worker, daemon=True, args=(
            r, own, cuts, width, height, exits,
            links[r - 1][1] if r else None, links[r][0] if r < shards - 1 else None, theirs))
        p.start()
        bosses.append(mine)
        procs.append(p)

    def ask(command, value=None):
        for b in bosses:
            b.send((command, value))
        return [b.recv() for b in bosses]

    # the busiest strip decides how long everyone waits, so sum its time per chunk
    done, critical, total_busy, last_busy = 0, 0.0, 0.0, [0.0] * shards
    start = time.perf_counter()
    while done < ticks:
        if rebalance_every:
            cuts = balanced_cuts(sum(ask("columns")), shards)
            moving = np.concatenate(ask("recut", cuts))
            column = moving[:, 1] // CELL
            for r, b in enumerate(bosses):
                b.send(moving[(column >= cuts[r]) & (column < cuts[r + 1])])
        chunk = min(rebalance_every or 10, ticks - done)
        report = ask("run", chunk)
        busy = [r[3] for r in report]
        critical += max(busy)
        total_busy += sum(busy)
        done += chunk
    seconds = time.perf_counter() - start
    final = np.concatenate(ask("stop"))
    for p in procs:
        p.join()
    return {"people": final, "evacuated": sum(r[1] for r in report), "seconds": seconds,
            "imbalance": critical * shards / total_busy if total_busy else 1.0,
            "hash": state_hash(final)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--people", type=int, default=200_000)
    ap.add_argument("--ticks", type=int, default=100)
    ap.add_argument("--shards", type=int, nargs="+", default=[1, 2, 4])
    a = ap.parse_args()
    width, height = 200, 100
    exits = np.array([[width * CELL - 1, height * CELL // 2], [width * CELL // 2, 0]])
    people = make_people(a.people, width, height)
    for shards in a.shards:
        for every in ([0] if shards == 1 else [0, 10]):
            r = simulate(people, width, height, exits, a.ticks, shards, every)
            r.pop("people")
            print(json.dumps({"shards": shards, "rebalance_every": every,
                              **{k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}}))


if __name__ == "__main__":
    main()
