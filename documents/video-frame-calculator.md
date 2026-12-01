# Mykee Video Frame Calculator

[← Back to the main README](../README.md)  ·  Category: `Mykee/Utils`

Three linked numbers: **seconds**, **fps** and **frames**. Give two of them and
the third is calculated:

- frames = seconds × fps
- seconds = frames ÷ fps
- fps = frames ÷ seconds

The frame count can also be fitted to the frame counts a video model accepts
(4n+1, 8n+1, 17k+5, ...), and the outputs always describe the **real clip**.

## Inputs

- **seconds**, **fps**, **frames** - type them, or connect a value straight
  onto the field (no extra input socket is needed).
  **seconds** and **fps** take up to 3 decimals (e.g. 23.976 or 29.97 fps);
  the arrows still step by 0.1 s and 1 fps.
- **calculate** - which of the three is the result. The calculated field is
  labelled `(calculated)`, and its typed or connected value is ignored. You
  rarely need to touch this combo, it switches by itself:
  - when you edit a field, the least recently edited of the other two becomes
    the calculated one - so the last two fields you changed are always the
    given ones;
  - a connected field is never the calculated one while an unconnected field
    is left (connect two fields and the third is calculated).
- **frame_rule** - the frame counts the video model accepts, in the form
  step × k + offset:

  | Preset | Valid frame counts |
  |---|---|
  | `off` | any whole number |
  | `4n+1 (Wan, HunyuanVideo)` | 1, 5, 9, 13, ... |
  | `8n+1 (LTX-Video)` | 1, 9, 17, 25, ... |
  | `17k+5 (MiniMax H3)` | 5, 22, 39, 56, ... |
  | `custom` | uses **frame_step** / **frame_offset** |

  Picking a preset fills frame_step / frame_offset, so you can see what it
  means; editing either number switches the preset to `custom`.
- **frame_step** - the step of the rule (the 4 in 4n+1). 0 or 1 means no rule.
- **frame_offset** - the offset of the rule (the 1 in 4n+1).
- **snap** - where a frame count that does not fit the rule goes: `nearest`
  (ties go up), `up` (next larger valid count) or `down` (next smaller one).

The frame rule applies to the frame count whether it is calculated or given:
a typed or connected frame count that does not fit is snapped too.

## Outputs

- **seconds** (FLOAT), **fps** (FLOAT), **frames** (INT)
- **seconds_text**, **fps_text**, **frames_text** (STRING) - the same values
  as text, with at most 3 decimals and no trailing zeros (e.g. `24`,
  `23.976`, `4.967`).

The outputs always describe the real clip: frames is a whole number that fits
the rule, and seconds / fps are recalculated from it, so
seconds = frames ÷ fps holds for the outputs. This matters for audio sync and
for anything that needs the true length. Examples:

- 5 s at 30 fps, 4n+1, nearest → 150 is not valid, so 149 frames and
  **4.967 s**.
- 5 s at 24 fps, 17k+5, nearest → 120 is not valid, so 124 frames and
  **5.167 s**.
- 5 s at 23.976 fps, no rule → 119.88 is rounded to 120 frames, so **5.005 s**.

The typed fields keep what you typed; only the calculated field and the
outputs change.

## Result box

A small box at the bottom of the node shows the result of the real clip, the
rule in use and, when the rule moved the frame count, the frame count that was
asked for (e.g. `asked 150 → 149 frames`). It updates live while you type. When
a value arrives through a connection it is not known in the browser, so the
box shows the result of the last run instead.

## Limits

seconds 0.001 - 86400, fps 0.001 - 1000, frames 1 - 100 000 000, frame_step
and frame_offset 0 - 10 000. A connected value outside these limits (or not a
number) stops the run with a clear error instead of producing a wrong result.
A connected frame_step / frame_offset is used only when frame_rule is
`custom`.
