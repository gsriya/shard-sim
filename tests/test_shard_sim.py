import numpy as np
import pytest

from shard_sim import CELL, balanced_cuts, make_people, simulate

W, H = 40, 20
EXITS = np.array([[W * CELL - 1, H * CELL // 2], [W * CELL // 2, 0]])


@pytest.mark.parametrize("shards,every", [(2, 0), (3, 0), (4, 0), (2, 5), (4, 5), (5, 7)])
def test_sharded_run_matches_single_process(shards, every):
    people = make_people(3000, W, H, seed=shards)
    one = simulate(people, W, H, EXITS, 60)
    many = simulate(people, W, H, EXITS, 60, shards, every)
    assert many["hash"] == one["hash"]
    assert many["evacuated"] == one["evacuated"] > 0


def test_nobody_is_lost_or_copied():
    r = simulate(make_people(3000, W, H), W, H, EXITS, 40, 4, 5)
    ids = r["people"][:, 0]
    assert len(set(ids)) == len(ids)
    assert len(ids) + r["evacuated"] == 3000


def test_everyone_gets_out_in_the_end():
    r = simulate(make_people(200, W, H), W, H, EXITS, 400, 3, 20)
    assert r["evacuated"] == 200 and len(r["people"]) == 0


def test_cuts_follow_the_crowd():
    counts = np.array([100, 100, 100, 100, 1, 1, 1, 1])
    assert balanced_cuts(counts, 2) == [0, 3, 8] or balanced_cuts(counts, 2) == [0, 2, 8]


def test_every_strip_keeps_a_column():
    counts = np.array([500, 0, 0, 0, 0])
    cuts = balanced_cuts(counts, 5)
    assert cuts == [0, 1, 2, 3, 4, 5]
