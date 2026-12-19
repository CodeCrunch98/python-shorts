"""
Fake Hacker Prank in Python (100% Harmless)
Code Crunch (@codecrunch98)

Plays a movie-style 'hacking' sequence in the terminal: a typewriter 'Connecting to
mainframe...' message, a wall of random hex numbers, progress bars for Firewall, Password and
Files, and a red 'ACCESS GRANTED'. At the end it reveals the joke: the script only prints text.
It does not read, change or send anything, and makes no network connections.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support.

How to run:
  python3 fake_hacker_prank.py
  It ends on its own after about 10 seconds.
"""

# Harmless prank: it only PRINTS text. Nothing is hacked.
import random, sys, time

G, R, Y, X = "\033[92m", "\033[91m", "\033[93m", "\033[0m"

def type_out(text, delay=0.03):
    for ch in text:                    # typewriter effect
        sys.stdout.write(ch)
        sys.stdout.flush()
        time.sleep(delay)
    print()

def bar(label, secs=1.5):
    for i in range(31):                # \r redraws the same line
        fill = "#" * i + "." * (30 - i)
        pct = i * 100 // 30
        sys.stdout.write(f"\r{G}{label:<11}[{fill}] {pct}%{X}")
        sys.stdout.flush()
        time.sleep(secs / 30)
    print()

type_out(G + "Connecting to mainframe..." + X)
for _ in range(10):                    # wall of random hex
    row = " ".join(f"{random.randrange(256):02X}" for _ in range(14))
    print(G + row + X)
    time.sleep(0.06)
bar("Firewall")
bar("Password")
bar("Files")
type_out(R + "ACCESS GRANTED" + X, 0.08)
time.sleep(1)
type_out(Y + "Just kidding! This script only prints text." + X)
