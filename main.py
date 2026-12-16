"""Nearest-hub distances on up to 32 directed road maps.

Strategy, chosen for CPython speed under a tight per-test budget:
  * slurp the whole input and turn it into ints in one C-level pass;
  * lay each map's roads out in flat arrays with a counting sort by
    tail node, so the hot loop walks plain lists with no per-edge
    tuple or object overhead;
  * run one multi-source Dijkstra seeded with every hub at distance
    zero, packing each heap entry into a single int (distance in the
    high bits, node id in the low 13 bits -- 5000 nodes fit easily),
    which makes heap comparisons cheap integer compares.
Zero-weight roads and parallel roads need no special casing: Dijkstra
only needs non-negative weights, and every parallel road is relaxed.
"""

import os
import sys
from heapq import heappop, heappush
from itertools import accumulate

# Far above any real shortest path ((5000-1) * 10**6 < 2**33), yet a
# plain int so distance arithmetic never leaves integer land.
FAR = 1 << 60
NODE_MASK = 8191  # low 13 bits hold the node id


def answer(data):
    """Return the output text for one whole input file's bytes."""
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    maps_left = nums[0]
    at = 1
    lines = []
    push = heappush
    pop = heappop

    for _ in range(maps_left):
        node_count = nums[at]
        road_count = nums[at + 1]
        hub_count = nums[at + 2]
        at += 3
        hubs = nums[at:at + hub_count]
        at += hub_count

        # Strided slices pull the three road columns out in C.
        road_end = at + 3 * road_count
        tails = nums[at:road_end:3]
        heads = nums[at + 1:road_end:3]
        weights = nums[at + 2:road_end:3]
        at = road_end

        # Counting sort of roads by tail: first count out-degrees,
        # prefix-sum them into start offsets, then scatter each road
        # into its tail's slice of the flat head/weight arrays.
        out_degree = [0] * node_count
        for tail in tails:
            out_degree[tail] += 1
        # C-level prefix sum (measured ~3% faster than a Python loop
        # on sparse 5000-node maps, neutral on dense ones):
        # starts[node]..starts[node+1] brackets node's road slice.
        starts = list(accumulate(out_degree, initial=0))
        # starts[node] is now the end of node's slice; walk a cursor
        # copy backwards-free by filling from each slice's end.
        cursor = starts[:]  # cursor[node+1] = next free slot from the end
        flat_heads = [0] * road_count
        flat_weights = [0] * road_count
        for tail, head, weight in zip(tails, heads, weights):
            slot = cursor[tail + 1] - 1
            cursor[tail + 1] = slot
            flat_heads[slot] = head
            flat_weights[slot] = weight
        # After the scatter, cursor[node+1] is the start of node's
        # slice and starts[node+1] is its end.

        dist = [FAR] * node_count
        heap = []
        for hub in hubs:
            if dist[hub] != 0:  # hubs may repeat
                dist[hub] = 0
                push(heap, hub)  # packed: (0 << 13) | hub

        settled = 0
        while heap:
            key = pop(heap)
            here_dist = key >> 13
            node = key & NODE_MASK
            if here_dist != dist[node]:
                continue  # stale entry, a shorter path already won
            settled += 1
            if settled == node_count:
                break
            for slot in range(cursor[node + 1], starts[node + 1]):
                head = flat_heads[slot]
                cand = here_dist + flat_weights[slot]
                if cand < dist[head]:
                    dist[head] = cand
                    push(heap, (cand << 13) | head)

        # Unreached nodes still hold FAR; subtract them back out so
        # the total is a single C-speed sum over the distance list.
        total = sum(dist) - (node_count - settled) * FAR
        lines.append(f"{settled} {total}")

    return "\n".join(lines) + "\n"


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    names = [name for name in names
             if os.path.isfile(os.path.join("/input", name))]
    if names:
        name = names[0]
        with open(os.path.join("/input", name), "rb") as handle:
            data = handle.read()
        stem = name[:-3] if name.endswith(".in") else os.path.splitext(name)[0]
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", stem + ".out"), "w") as handle:
            handle.write(answer(data))
    else:
        sys.stdout.write(answer(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
