"""
This 30-Line Python Script Makes YouTube Shorts
Code Crunch (@codecrunch98)

Makes a 6-second vertical YouTube Short (1080x1920) with Python. Pillow draws each frame: a
moving gradient background and your text, typed out letter by letter like a typewriter. The
frames are sent straight to ffmpeg, which encodes them into short.mp4.

Requirements:
  - Python 3
  - Pillow 10.1 or newer (pip install pillow)
  - ffmpeg

How to run:
  python3 shorts_maker.py
  python3 shorts_maker.py "Your first line" "Your second line"
  The video is saved as short.mp4 in the current folder.
"""

import subprocess, sys
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, SECONDS = 1080, 1920, 30, 6
LINES = sys.argv[1:] or ["Python was named",
                         "after Monty Python,", "not the snake."]
FONT = ImageFont.load_default(size=88)

def frame(t):
    img = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(img)
    for y in range(0, H, 10):              # moving gradient
        k = abs((y / H + t / 4) % 2 - 1)   # 0..1..0 loop
        d.rectangle([0, y, W, y + 10],
                    fill=(int(40 + 150*k), 30, int(170 - 90*k)))
    chars = int(t * 20)                    # typewriter
    y = H // 2 - 70 * len(LINES)
    for line in LINES:
        d.text((W // 2, y), line[:max(0, chars)], font=FONT,
               fill="white", anchor="mm", stroke_width=4)
        chars, y = chars - len(line), y + 140
    return img

cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
       "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
       "-i", "-", "-pix_fmt", "yuv420p", "short.mp4"]
ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for n in range(FPS * SECONDS):
    ff.stdin.write(frame(n / FPS).tobytes())
ff.stdin.close(); ff.wait(); print("Saved short.mp4")
