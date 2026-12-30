# Follow a person, object, place or voice

A picture shows who or what appears in the clip. A video shows a movement. A sound gives a voice to imitate. Experimental.

**File:** `magi2_home_references.json`

## Steps

The workflow is set up for a video. The two purple nodes, for a picture, are switched off.

**A video**

1. In *Load Video*, choose your own video of someone who moves, 2 to 30 seconds long.
2. In the prompt, call it `ref_1`. The workflow holds an example: a robot that dances exactly the movements of the dancer in `ref_1`.
3. Press Run.

**A video and a picture**

1. Select both purple nodes and press Ctrl+B to switch them on.
2. Choose the picture in *Load Image*, of any size, call it `ref_2` in the prompt and press Run.

**Only a picture**

1. Delete *Load Video* and the *Reference* node behind it. Switch the purple nodes on with Ctrl+B.
2. Choose the picture in *Load Image*. It is now `ref_1`.
3. Write a new prompt, such as "The person from ref_1, with the same face, hair and clothes, sits at a table." Press Run.

**More than one:** put one *MAGI-2 Home Reference* behind the other. They become `ref_1`, `ref_2` and so on. Connect the last one to both *Text Encode* and *Encode References*. `@Image1`, `@Video1` and `@Audio1` work as names too.

**A sound:** connect *Load Audio* to `audio` of a *Reference*. Not judged yet.

**How long and how many:** MAGI-2 was made for videos and sounds of 2 to 30 seconds, 60 seconds of each in all, and for up to 50 pictures, 10 videos and 10 sounds. More starts too, with a notice.

## Several pictures, several prompts, 6 steps

Up to 8 reference pictures for several clips in one run, with [Alissonerdx's LoRA](lora-6-steps.md). Experimental: a clip can have a hard cut. Two clips with 8 pictures took 4 min 18 s together, on [this PC](#time).

**File:** `magi2_home_references_lora_prompts.json`

1. Put the LoRA into `models/loras`: [step 1 of its page](lora-6-steps.md#steps).
2. Choose your pictures in *Picture 1* and *Picture 2*.
3. In every prompt, write one line per picture: what it shows, what to keep, what to leave out. Then use its name in the scene. The workflow holds two examples.
4. Press Run. Every prompt becomes its own video.

**More pictures:** select *Picture 3* and *ref_3*, press Ctrl+B to switch them on, and add `ref_3` to the prompts. Switch on 4 to 8 the same way, in order.

**More prompts:** set their number in `prompts`.

`image_scale` is already at 0.5 in this workflow.

*Time Estimate* is connected and shows the time before you start.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `video_scale` | *Encode References* | The size of a reference video. Keep 0.5, as in the workflow: half size is the tested setting. It costs a quarter of full size |
| `image_scale` | *Encode References* | The same for pictures. 1 is the default. With several pictures, set 0.5: see [Time](#time) |
| `video_sound` | *Reference* | Off: the sound inside the video is not used |

## Time

Every reference makes each step longer. For a 5-second clip at 896×512, a picture at full size adds a seventh to the tokens that the card computes. A 5-second video adds a quarter at half size and doubles them at full size. The node shows the exact number.

**With several reference pictures, set `image_scale` to 0.5:** two clips with 8 pictures took 4 min 18 s instead of 7 min 34 s, and faces, clothes and writing stayed the same. Both runs: 896×512, 5 seconds, 6 steps with [Alissonerdx's LoRA](lora-6-steps.md), an RTX 5090 with 24 GB in use, 32 GB of RAM.

## What we saw

With a picture, face, hair and jacket were right in all five clips, but four had a hard cut. With a reference video, in two of three clips a robot follows the dancer's turns for 3.4 seconds. None follows her sudden change of direction. [Results](../results.md#what-was-judged)

## What goes wrong most often

- **The clip begins with your picture, then cuts.** One of our five clips with a reference picture came out without a hard cut. Two others begin with the picture, two cut in the middle. Try another seed.
- **The movement of a reference video gets lost** after a sudden change of direction, in all three clips.
- **"The text was encoded with references, but this sampler gets none."** The clip ignores them. Connect *Encode References* to `ref_latents` of the sampler.
