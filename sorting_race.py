"""
Quick Sort vs Bubble Sort: Who Wins?
Code Crunch (@codecrunch98)

Races three sorting algorithms (bubble sort, insertion sort and quick sort) on the same
shuffled list of bars, shown as three lanes of animated bars in the terminal. Each algorithm is
written as a generator that pauses after every comparison, so all three move one step at a
time and you can see how many steps each one needs. The bars being compared are highlighted
in red, and each lane shows its step count and finishing place.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 34x30 characters. Colour support is needed.

How to run:
  python3 sorting_race.py
  The race ends on its own when all three sorts finish.
"""

import random, time
N, ROWS = 32, 8                    # 32 bars, 8 rows tall per lane
BARS = " \u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588"   # 0/8 .. 8/8 of a cell

def bubble(a):
    for i in range(len(a)):
        for j in range(len(a) - 1 - i):
            yield j, j + 1                 # one comparison = one step
            if a[j] > a[j + 1]:
                a[j], a[j + 1] = a[j + 1], a[j]

def insertion(a):
    for i in range(1, len(a)):
        j = i
        while j > 0:
            yield j - 1, j
            if a[j - 1] <= a[j]:
                break
            a[j - 1], a[j] = a[j], a[j - 1]
            j -= 1

def quick(a, lo=0, hi=None):
    if hi is None:
        hi = len(a) - 1
    if lo >= hi:
        return
    p = lo
    for i in range(lo, hi):
        yield i, hi                        # compare with the pivot
        if a[i] < a[hi]:
            a[i], a[p] = a[p], a[i]
            p += 1
    a[p], a[hi] = a[hi], a[p]
    yield from quick(a, lo, p - 1)
    yield from quick(a, p + 1, hi)

def lane(r):
    name, a, hot, steps, place = r["name"], r["a"], r["hot"], r["steps"], r["place"]
    tag = f"  \x1b[92m#{place} DONE" if place else ""
    out = [f"\x1b[97m{name:<15}\x1b[93m{steps:>4} steps{tag}\x1b[0m"]
    for row in range(ROWS - 1, -1, -1):
        line = ""
        for k, v in enumerate(a):
            level = max(0, min(8, v - row * 8))
            colour = "\x1b[92m" if place else "\x1b[91m" if k in hot else "\x1b[96m"
            line += colour + BARS[level]
        out.append(line + "\x1b[0m")
    return "\n".join(out)

data = list(range(2, 2 * N + 1, 2))        # bar heights 2..64 eighths
random.shuffle(data)
racers = [{"name": n, "a": data[:], "hot": (), "steps": 0, "place": 0}
          for n in ("BUBBLE SORT", "INSERTION SORT", "QUICK SORT")]
for r, algo in zip(racers, (bubble, insertion, quick)):
    r["gen"] = algo(r["a"])
finished = 0
while finished < len(racers):
    for r in racers:
        if r["place"]:
            continue
        try:
            r["hot"] = next(r["gen"])
            r["steps"] += 1
        except StopIteration:
            finished += 1
            r["place"], r["hot"] = finished, ()
    print("\x1b[H\x1b[2J" + "\n\n".join(lane(r) for r in racers), flush=True)
    time.sleep(0.03)
time.sleep(2)
