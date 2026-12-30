# A video for your sound

Your sound is kept, and the model makes a video with it.

**File:** `magi2_home_guide_audio.json`

## Steps

1. Choose the sound in *Load Audio*.
2. In the prompt, say what happens and what one hears: who speaks and what they say, or what makes the noise.
3. Set `seconds` to the length of the sound.
4. Press Run.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `seconds` | *Empty Latent* | If the sound is longer, its end is not used. If it is shorter, the model makes the sound after it |
| `width`, `height` | *Empty Latent* | As in [text to video](text-to-video.md#settings-that-matter) |
| `seed` | *Sampler* | Another number gives another picture for the same sound |

## Time

About the same as [text to video](text-to-video.md#time).

## What we saw

A basketball fell through the net with the loud hit in the sound. The letters on the shirt were garbled.

## What goes wrong most often

- **You want the voice, but other words.** That is another task: give the voice as a [reference](references.md).
