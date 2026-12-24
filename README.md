# A Renault FT tank, written as code

Renault FT No. 73523 stands in the Army Museum in Paris. Claude Opus 5.6 looked at photos of it and wrote this copy as Python: about 1,700 lines that Blender turns into a GLB file with 150,000 triangles, a bone for every track link and three animations.

There is no mesh file to start from and no photo pixel in the textures. Change a line, run the script, and only what that line describes changes.

![The tank is repainted from olive to sand and turns once around](media/turn.webp)

[Watch the film, 52 seconds (MP4)](media/film.mp4)

![A photo of the real tank on the left, the model from the same spot on the right](media/photo-and-model.jpg)

*Left: the real tank, photo by Dudva, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0), cropped. Right: the model, seen from where the photo was taken.*

## Just want the model?

- [`models/renault-ft.glb`](models/renault-ft.glb), the museum paint
- [`models/renault-ft-sand.glb`](models/renault-ft-sand.glb), the sand paint

Scale is in metres. The clips are `idle` (2 s, loop), `drive` (4 s, loop, on the spot) and `fire` (5.2 s, once). While `drive` plays, move the tank forward at 1.922 m/s, which is +Z in glTF, and the track links on the ground stay where they are.

## Build it yourself

You need [Blender](https://www.blender.org/download/) and nothing else. This was built with version 5.2.2.

```bash
blender -b --factory-startup --python-exit-code 1 -P src/build.py
```

This writes `result.glb` next to `src/`. It takes about 6 to 8 minutes on an Apple Silicon Mac, nearly all of it for painting the 4096-pixel textures. While you try things, use smaller textures or no paint at all:

```bash
blender -b --factory-startup --python-exit-code 1 -P src/build.py -- quick.glb --tex 1024
blender -b --factory-startup --python-exit-code 1 -P src/build.py -- clay.glb --clay
```

The first takes about a minute and a half, the second about ten seconds.

## Change one line

![The same tank in museum paint and in sand paint](media/one-line.jpg)

`edits/` holds two patches of one line each:

```bash
git apply edits/sand.diff     # four paint colours
git apply edits/number.diff   # the number on the side: 73523 becomes 25375
```

Rebuild, then ask what is different:

```bash
python3 tools/compare_glb.py models/renault-ft.glb result.glb --pixels
```

For the number, two of the 325 chunks of data in the file change:

```
325 chunks compared: 2 bones, 272 clip, 11 image, 40 mesh
description: the same
changed:
  image FT_turret_frames_orm: 3,653 of 4,194,304 pixels (0.09 %)
  image FT_turret_frames_color: 6,767 of 16,777,216 pixels (0.04 %)
```

All of those pixels lie where the digits are. The sand paint changes the three colour images and nothing else. `--pixels` needs numpy and ffmpeg; without it the script needs only Python.

Good places to start in `src/paint.py`: `PAL` is the palette, `DUST` and `WEAR` turn the dirt and the wear up or down.

## The same file every time

Full builds on one Mac with Blender 5.2.2 gave the same file, byte for byte:

```
9e32b39fe9657b4ed31ad348912689c8162e0735e36ffde64c65aa339a1d4ed7  renault-ft.glb
eafff52a6f47654aa73e4f729cf217df00a306c95836cafcec612762f33d0740  renault-ft-sand.glb
```

Another machine or another Blender version may give other last digits; that has not been tested. The textures are baked on the processor for this reason: on the graphics card the last digits changed from run to run. `GPU_BAKE=1` in front of the command brings the card back, quicker and not repeatable.

## How close it is

`tools/outline.py` lays the outline of the model over the outline of the real tank and measures the shared area against the area of both together. 1 would be a perfect fit.

| Photo | Overlap |
| --- | --- |
| `side.jpg` | 0.971 |
| `right.jpg` | 0.969 |
| `left_cut.jpg` | 0.967 |
| `above.jpg` | 0.958 |

This says the shape is right from four directions. It says nothing about the paint, which is still too even up close, with too little dirt around the rivets.

**Invented, because no photo shows it:** the underside, the rear axle, the final drive, the inner faces of the frames, the inside of the tail, the muzzle flash and every movement.

**Known to differ from the real tank:**

- the camouflage patches and the dirt are painted by noise, not traced, so no single scratch or run is where the real one is
- the driver's visor is shut; one photo shows it raised
- the cast lettering on the track frames and the small chain beside the front hatch are missing

The photos hold no measure, so the scale comes from a published figure, the overall track width of 1.74 m. At that scale the model is 4.72 m long with its tail and 2.20 m high. The published figures are about 5.0 m and 2.14 m.

## How it was made

The person's part was two short requests: to try something real instead of a cartoon, and later to do a second pass. Claude picked the tank and the photos, worked out where each photo was taken from, wrote the shapes, rendered them from the same spots, put the renders next to the photos and corrected what was off, many times over. The first pass used three photos, the second two more.

The code is as Claude left it. Lines are long and dense.

## What is here

| | |
| --- | --- |
| `src/` | the tank: `build.py` runs everything, `tank.py`, `rear.py` and `cupola.py` hold the shapes, `rivets.json` the rivet positions measured on the photos, `paint.py` and `marks.py` the paint, `anim.py` the clips, `geo.py` the helpers |
| `models/` | the finished files |
| `edits/` | the two patches |
| `photos/` | the photos, their authors and licences |
| `tools/compare_glb.py` | what differs between two GLB files |
| `tools/outline.py` | the outline measurement above |
| `tools/compare.py` | renders the model from where a photo was taken and puts the two side by side |
| `tools/check.py` | reads the GLB as a game would: clips, loops, track speed, triangle count |
| `tools/turntable.py` | renders the turning shot from the film |

Each tool starts with the command that runs it.

## Licence

The code and the two models are under the [MIT licence](LICENSE). The photos are not: each keeps its author's Creative Commons licence, and so do the film, the side-by-side picture and the traced outlines made from them. [The list is in `photos/README.md`](photos/README.md).
