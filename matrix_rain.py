"""
I Recreated the Matrix in Python
Code Crunch (@codecrunch98)

Draws the Matrix 'digital rain' of falling katakana characters and digits, frame by frame.
Each frame, the previous image is darkened a little so the trails fade, and each column draws
a new random character at its drop position before moving down. The script does not open a
window: it writes raw RGB frames to standard output, so you pipe them into ffmpeg to make an
MP4 video.

Requirements:
  - Python 3
  - Pillow (pip install pillow)
  - The Noto Sans CJK font (NotoSansCJK-Bold.ttc), for the katakana characters
  - ffmpeg

How to run:
  python3 matrix_rain.py | ffmpeg -f rawvideo -pix_fmt rgb24 -s 1080x1920 -r 30 -i - -pix_fmt yuv420p matrix.mp4
  This saves a 25-second 1080x1920 video called matrix.mp4.
"""

import sys
from random import choice, randrange
from PIL import Image, ImageDraw
from PIL import ImageFont

W, H, S = 1080, 1920, 40
R = H // S
CHARS = "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿ0123456789"
G = (0, 255, 70)
FONT = "NotoSansCJK-Bold.ttc"
font = ImageFont.truetype(FONT, S)
cols = range(W // S)
drops = [-randrange(R) for _ in cols]
img = Image.new("RGB", (W, H))

def frame():
    global img
    img = img.point(lambda v: v * .86)
    d = ImageDraw.Draw(img)
    for i, y in enumerate(drops):
        c = choice(CHARS)
        d.text((i*S, y*S), c, G, font)
        if y > R: y = -randrange(R)
        drops[i] = y + 1
    return img

if __name__ == "__main__":
    out = sys.stdout.buffer
    for _ in range(30 * 25):  # 25 sec
        out.write(frame().tobytes())
