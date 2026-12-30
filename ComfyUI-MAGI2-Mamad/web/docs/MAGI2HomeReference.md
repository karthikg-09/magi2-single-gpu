A person, an object, a place, a style, a movement or a voice for the clip to follow. Experimental.

- Picture: the clip takes over face, hair and clothes. Four of our five test clips had a hard cut; two of them begin with the picture itself. Try several seeds and keep the best clip.
- Video: the clip can follow the movements. In two of three clips the robot follows the dancer's turns for 3.4 seconds. None follows her sudden change of direction (`video_scale` 0.5).

One node behind the other gives `ref_1`, `ref_2` and so on. Connect the last one to *Text Encode* and to *Encode References*, use the names in the prompt, and say what to keep from each picture.

- **`references`** (wire): the references before this one
- **`image`** (wire): a picture; each one of a batch is its own reference. About 4,100 tokens, a seventh of a 5 s clip at 896×512
- **`video`** (wire): a video, best from 2 to 30 s long. 5 s at full size: as many tokens as the clip itself
- **`audio`** (wire): a sound, best from 2 to 30 s long. Beside a video, it replaces the video's own
- **`fps`** (default 12.5): frames per second of a video that comes as single frames
- **`video_sound`** (default on): also uses the sound inside the video
- **`too_long`** (default stop): for a video or sound of more than 30 s. stop: it is used whole, and a notice says so. cut: only its first 30 s are used

The reference nodes of MAGI-2-ComfyUI and ComfyUI-MAGI2Wrapper fit our nodes too.
