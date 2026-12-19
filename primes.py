"""
Same Python Code, 18x Faster (PyPy vs Python)
Code Crunch (@codecrunch98)

Counts how many prime numbers there are below 2,000,000 and prints how long it took.
It checks each number by trial division: it tries dividing by 2, 3, 4 and so on up to the
square root, and stops early if it finds a divisor. Because the code is pure Python with lots
of loops, it is a simple speed test for comparing regular Python (CPython) with PyPy, which
runs the same file much faster.

Requirements:
  - Python 3 (standard library only). PyPy 3 is optional, for the speed comparison.

How to run:
  python3 primes.py
  pypy3 primes.py
"""

import time

def count_primes(n):
    count = 0
    for i in range(2, n):
        j = 2
        while j * j <= i:
            if i % j == 0:
                break
            j += 1
        else:
            count += 1
    return count

t0 = time.time()
n = count_primes(2_000_000)
t = time.time() - t0
print(f"{n} primes in {t:.2f}s")
