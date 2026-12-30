# Start or end with your picture

The first frame of the clip is your picture; the model makes the rest.

**File:** `magi2_home_first_frame.json`

## Steps

1. Choose the picture in *Load Image*.
2. In the prompt, say what happens next: who moves, how, and what one hears.
3. Press Run.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `width`, `height` | *Empty Latent* | Take the shape of your picture, in steps of 16. Upright picture: 512 and 896 |
| `frame_fit` | *Empty Latent* | For a picture of another shape. `crop` cuts the edges, `pad` adds black, `stretch` distorts |
| `seed` | *Sampler* | Another number gives another continuation |

## Time

About the same as [text to video](text-to-video.md#time).

## What goes wrong most often

- **The contrast is harder than in a clip from text alone.** We saw it most in a hazy scene. More bits do not change it.
- **A similar person appears twice.** This happened in a crowd. Choose a picture with few people.
- **A movement breaks.** Try another seed.
- **Your picture is cut.** Set the clip to the picture's shape, or `frame_fit` to `pad`.

## The last picture

**Experimental:** the model was not made for it. 2 of our 5 test clips came out right.

**File:** `magi2_home_first_last_frame_lora_6_steps.json`

1. Choose your pictures in *First picture* and *Last picture*. A last picture alone works less well.
2. In the prompt, say how the scene gets from the first picture to the last.
3. Make several seeds, for example with `batch_size`, and keep the best.

The workflow makes [6 steps with Alissonerdx's LoRA](lora-6-steps.md). For 16 steps, bypass *MAGI-2 Home Load LoRA* and set `steps` to 16. In a workflow of your own, connect the picture to `last_frame` of *MAGI-2 Home Empty Latent*.

Our tests, at 640×368 with 16 steps and without the LoRA:

| Given | Scene, seed | Result |
|---|---|---|
| first and last | dancer, 42 | right: she spins and lands in the given pose |
| first and last | station, 42 | wrong: a second man in the same suit gets the hug |
| last | station, 42 | right |
| last | station, 7 | wrong: they hug at the start too |
| last | dancer, 42 | wrong: a cut to the picture at the very end |

The clip ends one frame before your picture: as the last frame, the picture itself could flicker. With a first and a last picture, it can be up to 2 frames longer or shorter than you asked for. With a last picture alone, the model often shows it at the beginning too. All pictures came from our own clips; photos are not tested.

To show a person without starting from the picture, use [references](references.md).
