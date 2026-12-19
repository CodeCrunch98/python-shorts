"""
4 Secret Jokes Hidden Inside Python
Code Crunch (@codecrunch98)

Shows four jokes hidden inside Python itself. It asks Python for curly braces with
'from __future__ import braces' and prints the funny SyntaxError, shows that hash(inf) is the
digits of pi, prints a line of the Zen of Python and decodes its scrambled ROT13 source, and
points you to 'import antigravity'.

Requirements:
  - Python 3 (standard library only).

How to run:
  python3 easter_eggs.py
"""

# 4 jokes hidden inside Python. Run: python3 easter_eggs.py
import codecs, contextlib, io

print("1) Ask Python for curly braces:")
try:
    compile("from __future__ import braces", "egg", "exec")
except SyntaxError as err:
    print("   SyntaxError:", err.msg)

print("2) The hash of infinity:")
print("  ", hash(float("inf")))      # digits of pi!

print("3) import this:")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    import this                      # prints the Zen of Python
print("  ", buf.getvalue().splitlines()[2])
print("   ...but its source code is scrambled:")
secret = this.s.splitlines()[0]
print("  ", secret)
print("   ROT13:", codecs.decode(secret, "rot13"))

print("4) Try this one yourself:")
print("   import antigravity  # opens an xkcd comic")
