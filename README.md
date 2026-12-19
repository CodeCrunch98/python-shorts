# Code Crunch: Python Shorts code

Standalone Python scripts from the [Code Crunch](https://www.youtube.com/@codecrunch98) YouTube Shorts. Each file is the full code from that Short, ready to copy and run.

Most scripts only use the Python standard library and draw in the terminal. Run them with `python3 <file>.py` in a terminal that supports colours (press Ctrl+C to stop animations).

| Short | Code | What it does |
|---|---|---|
| [I Ran Langton's Ant for 11,000 Steps in Python](https://youtube.com/shorts/evorB6qCOys) | [`langtons_ant.py`](./langtons_ant.py) | An ant follows two simple rules on a grid and, after thousands of steps, builds a 'highway' all by itself. |
| [Watch 2 Python Waves Cancel Each Other Out](https://youtube.com/shorts/P7O_lLMBcyU) | [`water_ripples.py`](./water_ripples.py) | Two drops make ripples in a text-mode water tank; where they meet, the waves add up or cancel out. |
| 3 Simple Rules Make These Dots Flock in Python | [`boids_flocking.py`](./boids_flocking.py) | Random dots turn into a flock using three rules: separation, alignment and cohesion, then scatter from a hawk. |
| Spinning Circles Drew This Star in Python | [`fourier_circles.py`](./fourier_circles.py) | A chain of spinning circles, one per Fourier term, traces a star shape. |
| I Let Python Place Random Dots… It Drew a Triangle | [`chaos_game.py`](./chaos_game.py) | Random jumps toward random corners draw the Sierpinski triangle, then a snowflake. |
| Python Shows the Butterfly Effect in 30 Seconds | [`double_pendulum.py`](./double_pendulum.py) | Three double pendulums start almost the same and drift onto completely different paths: chaos. |
| I Coded Fireworks in Python (One Is a Heart ❤️) | [`fireworks.py`](./fireworks.py) | Rockets launch and burst into colourful fireworks in the terminal, and one of them is a heart. |
| Quick Sort vs Bubble Sort: Who Wins? | [`sorting_race.py`](./sorting_race.py) | Watch quick sort and bubble sort race side by side as animated bars. |
| This Maze Builds Itself, Then Solves Itself | [`maze_solver.py`](./maze_solver.py) | Python carves a random maze, then finds the path from start to finish. |
| This Fire Is Made of Text (Python) | [`fire.py`](./fire.py) | A flickering fire drawn entirely with text characters and true colour. |
| I Made Conway's Game of Life in Python | [`game_of_life.py`](./game_of_life.py) | Conway's Game of Life with a glider gun that shoots a new glider every 30 generations. |
| Will It Hit the Corner? Bouncing Logo in Python | [`dvd_bounce.py`](./dvd_bounce.py) | A logo bounces around the terminal, changing colour on every wall hit. Will it hit the corner? |
| I Made a Christmas Tree in Python | [`christmas_tree.py`](./christmas_tree.py) | A Christmas tree made of text, with chasing lights and falling snow. |
| This 35-Line Python Script Draws a 3D Donut | [`donut.py`](./donut.py) | A spinning 3D donut rendered in ASCII, in about 35 lines. |
| I Recreated the Matrix in Python | [`matrix_rain.py`](./matrix_rain.py) | Matrix digital rain drawn frame by frame with Pillow, piped into ffmpeg to make a video. |
| This 30-Line Python Script Makes YouTube Shorts | [`shorts_maker.py`](./shorts_maker.py) | A short Python script that renders a vertical YouTube Short with a moving gradient and typewriter text. |
| Same Python Code, 18x Faster (PyPy vs Python) | [`primes.py`](./primes.py) | Count the primes below 2,000,000 and time it, then run the same file with PyPy to compare speed. |
| 4 Secret Jokes Hidden Inside Python | [`easter_eggs.py`](./easter_eggs.py) | Four jokes hidden inside Python: the braces SyntaxError, the hash of infinity, the scrambled Zen, and antigravity. |
| Fake Hacker Prank in Python (100% Harmless) | [`fake_hacker_prank.py`](./fake_hacker_prank.py) | A movie-style 'hacking' sequence that only prints text. Nothing is hacked. |

## Extra requirements

- `matrix_rain.py`: needs Pillow (`pip install pillow`), the Noto Sans CJK font, and ffmpeg. It writes raw frames to stdout, so pipe it: `python3 matrix_rain.py | ffmpeg -f rawvideo -pix_fmt rgb24 -s 1080x1920 -r 30 -i - -pix_fmt yuv420p matrix.mp4`
- `shorts_maker.py`: needs Pillow (`pip install pillow`) and ffmpeg. It saves `short.mp4`. You can pass your own lines: `python3 shorts_maker.py "Hello" "World"`
- `primes.py`: runs on plain Python. To race it, also run it with [PyPy](https://pypy.org/).
