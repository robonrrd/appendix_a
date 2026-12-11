# Appendix A: Random Dungeon Generation

This is a Python implementation of the random dungeon generation tables in Appendix A of the AD&D 1st edition Dungeon Master's Guide (pp. 169-172).

<img src="./header.png">


## Requirements
```
pip install numpy
pip install Pillow
```

## How to run

    python3 random_dungeon.py --help                  # prints a description of the command line arguments
    python3 random_dungeon.py                         # random seed + random starting area
    python3 random_dungeon.py --seed 2024 --start 3   # reproducible; starter area 3
    python3 random_dungeon.py --start room --rooms 30 # begin with a TABLE V room, not standard start room; ~30 areas
    python3 random_dungeon.py --manual                # roll real dice and type the results in

The code generates:
- `PREFIX.png`, the map, using the classic AD&D 1e blue background map style
- `PREFIX.log`, the full narrated transcript of the dungeon generation
- `PREFIX.key.txt` (the DM-only record of monsters, treasure, and traps


## Code structure

* `tables.py`  - The generation tables transcribed from the Appendix A
* `engine.py`  - Roll dice and uses the tables to generate passages and rooms. Every roll is narrated.
* `render.py`  - Draws the map.


## Notes

The rules, of course, are slightly ambiguous.  I have commented in the code where I made interpretations ("[my call]"), which are also called out in the generatrion transcript so they can be over-ruled by the user.

## To Do
I have not implemented Appendix C's random monster encounter table yet