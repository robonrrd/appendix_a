#!/usr/bin/env python3
"""
Generate a random dungeon level with the AD&D DMG Appendix A procedure, narrating every roll.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import Generator
from render import render


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seed", type=int, help="random seed (reproducible dungeons)")
    ap.add_argument(
        "--start",
        default="random",
        choices=["random", "room", "1", "2", "3", "4", "5"],
        help="starting area: a starter sheet (1-5), a TABLE V room, or random (default)",
    )
    ap.add_argument(
        "--rooms",
        type=int,
        default=25,
        help="approximate number of rooms/chambers/caves (default 25)",
    )
    ap.add_argument(
        "--width", type=int, default=80, help="sheet width in 10' squares (default 80)"
    )
    ap.add_argument(
        "--height",
        type=int,
        default=60,
        help="sheet height in 10' squares (default 60)",
    )
    ap.add_argument(
        "--level",
        type=int,
        default=1,
        help="dungeon level, scales treasure (default 1)",
    )
    ap.add_argument(
        "--out",
        default="dungeon",
        help="output prefix: writes PREFIX.png, PREFIX.log, PREFIX.key.txt",
    )
    ap.add_argument(
        "--manual",
        action="store_true",
        help="type in your own dice rolls instead of rolling them",
    )
    ap.add_argument(
        "--quiet",
        action="store_true",
        help="do not print the transcript (it is still saved)",
    )
    ap.add_argument(
        "--ppf",
        type=int,
        default=4,
        help="map pixels per foot (default 4 = 40 px per square)",
    )
    args = ap.parse_args()

    g = Generator(
        seed=args.seed,
        manual=args.manual,
        cells_w=args.width,
        cells_h=args.height,
        max_areas=args.rooms,
        level=args.level,
        echo=not args.quiet,
    )
    g.generate(args.start)
    with open(args.out + ".log", "w") as f:
        f.write("\n".join(g.transcript) + "\n")
    with open(args.out + ".key.txt", "w") as f:
        f.write(g.side_record_text() + "\n")
    size = render(g, args.out + ".png", ppf=args.ppf)

    print(
        f"\nWrote {args.out}.png ({size[0]}x{size[1]}), {args.out}.log and {args.out}.key.txt  (seed {g.seed})"
    )


if __name__ == "__main__":
    main()
