"""
ComfyUI-Mykee-Nodes / Mykee Video Frame Calculator

Three linked numbers: seconds, fps and frames. Two of them are given, the
third is calculated from them:

    frames  = seconds * fps
    seconds = frames / fps
    fps     = frames / seconds

Frame rule (optional): many video models only accept frame counts of the form
step * k + offset (4n+1 for Wan / HunyuanVideo, 8n+1 for LTX-Video, 17k+5 for
MiniMax H3). With frame_step > 1 the frame count - calculated or given - is
snapped to the nearest / next / previous valid count (the snap setting).

The outputs always describe the real clip: frames is a whole (and, with a
frame rule, valid) count, and seconds / fps are recalculated from it, so
seconds == frames / fps holds for every output. Example: 5 s at 30 fps with
4n+1 gives 149 frames and 4.967 seconds, not 5.

- seconds / fps / frames: plain widgets; each one can also be connected
  directly (no extra input socket is declared for them).
- calculate: which of the three is the result. The frontend
  (web/mykee_frame_calculator.js) switches it automatically: editing a field
  makes the least recently edited of the other two the calculated one, and a
  connected field is never the calculated one while an unconnected field is
  left. The typed / connected value of the calculated field is ignored.
- frame_rule: a preset (fills frame_step / frame_offset) or "custom". A preset
  wins over the frame_step / frame_offset values; editing either of those in
  the frontend switches the preset to "custom".
- frame_step: 0 or 1 = no frame rule. frame_offset: the "+b" of step * k + b.
- snap: nearest (ties go up), up or down.

Outputs: seconds (FLOAT), fps (FLOAT), frames (INT) and the same three as text
(STRING, at most 3 decimals, trailing zeros dropped).

The node is an output node only so it can report the last result to the
frontend (a client-side box, never a node input).
"""

import math

FIELDS = ["frames", "seconds", "fps"]
CUSTOM = "custom"
# label -> (step, offset)
PRESETS = {
    "off": (0, 0),
    "4n+1 (Wan, HunyuanVideo)": (4, 1),
    "8n+1 (LTX-Video)": (8, 1),
    "17k+5 (MiniMax H3)": (17, 5),
}
RULE_CHOICES = list(PRESETS) + [CUSTOM]
SNAP_MODES = ["nearest", "up", "down"]

MIN_SECONDS = 0.001
MAX_SECONDS = 86400.0  # 24 hours
MIN_FPS = 0.001
MAX_FPS = 1000.0
MIN_FRAMES = 1
MAX_FRAMES = 100_000_000
MAX_STEP = 10_000
MAX_OFFSET = 10_000
TEXT_DECIMALS = 3
NAME = "[Mykee Video Frame Calculator]"


def _number(value, name):
    """A finite float from a typed or connected value, else a clear error."""
    if isinstance(value, bool):
        raise ValueError(f"{NAME} {name}: a number is expected, not a boolean.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{NAME} {name}: {value!r:.60} is not a number.") from None
    if not math.isfinite(number):
        raise ValueError(f"{NAME} {name}: the value must be a finite number.")
    return number


def _checked(value, low, high, name):
    value = _number(value, name)
    if value < low or value > high:
        raise ValueError(f"{NAME} {name} = {value:g} is out of range ({low:g} - {high:g}).")
    return value


def _round_half_up(value):
    return int(math.floor(round(value, 6) + 0.5))  # round(.., 6) swallows float noise


def format_number(value):
    """At most 3 decimals, no trailing zeros: 24.0 -> '24', 23.976023 -> '23.976'."""
    text = f"{round(float(value), TEXT_DECIMALS):.{TEXT_DECIMALS}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def resolve_rule(frame_rule, frame_step, frame_offset):
    """(step, offset); step 0 means no frame rule."""
    if frame_rule in PRESETS:
        step, offset = PRESETS[frame_rule]
    else:
        step = int(_checked(frame_step, 0, MAX_STEP, "frame_step"))
        offset = int(_checked(frame_offset, 0, MAX_OFFSET, "frame_offset"))
    if step <= 1:
        return 0, 0
    return step, offset


def snap_frames(raw, step, offset, snap):
    """raw (float frame count) -> a whole count; with a rule, step * k + offset."""
    if step <= 1:
        return max(MIN_FRAMES, min(MAX_FRAMES, _round_half_up(raw)))
    k_min = 0 if offset >= MIN_FRAMES else math.ceil((MIN_FRAMES - offset) / step)
    k_max = (MAX_FRAMES - offset) // step
    if k_max < k_min:
        raise ValueError(f"{NAME} frame rule {step}k+{offset} has no valid frame count.")
    k = round((raw - offset) / step, 6)  # swallow float noise like 29.9999999
    if snap == "up":
        k = math.ceil(k)
    elif snap == "down":
        k = math.floor(k)
    else:  # nearest, ties go up
        k = math.floor(k + 0.5)
    k = max(k_min, min(k_max, k))
    return step * k + offset


def compute_values(seconds, fps, frames, mode, step=0, offset=0, snap="nearest"):
    """
    {"seconds", "fps", "frames", "requested_frames"}: the real clip. The field
    named by mode is calculated; frames is snapped to the rule; seconds / fps
    are then recalculated from the final frame count.
    """
    if mode not in FIELDS:
        mode = "frames"
    if mode == "frames":
        seconds = _checked(seconds, MIN_SECONDS, MAX_SECONDS, "seconds")
        fps = _checked(fps, MIN_FPS, MAX_FPS, "fps")
        requested = seconds * fps
        frames = snap_frames(requested, step, offset, snap)
        seconds = frames / fps  # real length
    elif mode == "seconds":
        fps = _checked(fps, MIN_FPS, MAX_FPS, "fps")
        requested = _round_half_up(_checked(frames, MIN_FRAMES, MAX_FRAMES, "frames"))
        frames = snap_frames(requested, step, offset, snap)
        seconds = frames / fps
    else:  # "fps"
        seconds = _checked(seconds, MIN_SECONDS, MAX_SECONDS, "seconds")
        requested = _round_half_up(_checked(frames, MIN_FRAMES, MAX_FRAMES, "frames"))
        frames = snap_frames(requested, step, offset, snap)
        fps = frames / seconds
    return {
        "seconds": float(seconds),
        "fps": float(fps),
        "frames": int(frames),
        "requested_frames": float(requested),
    }


class MykeeVideoFrameCalculator:
    CATEGORY = "Mykee/Utils"
    FUNCTION = "run"
    RETURN_TYPES = ("FLOAT", "FLOAT", "INT", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("seconds", "fps", "frames", "seconds_text", "fps_text", "frames_text")
    OUTPUT_TOOLTIPS = (
        "Real length in seconds (frames / fps).",
        "Frame rate (frames per second).",
        "Number of frames (valid for the frame rule, if one is set).",
        "Real length in seconds as text (max. 3 decimals).",
        "Frame rate as text (max. 3 decimals).",
        "Number of frames as text.",
    )
    # OUTPUT_NODE + the "ui" result below fill the result box drawn by
    # web/mykee_frame_calculator.js (client-side only, never a node input).
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seconds": (
                    "FLOAT",
                    {
                        "default": 5.0,
                        "min": MIN_SECONDS,
                        "max": MAX_SECONDS,
                        "step": 0.1,
                        "round": 0.001,
                        "precision": 3,  # decimals; otherwise derived from step (1 decimal)
                        "tooltip": "Length in seconds. Type it, or connect it from another node.",
                    },
                ),
                "fps": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": MIN_FPS,
                        "max": MAX_FPS,
                        "step": 1.0,
                        "round": 0.001,
                        "precision": 3,  # decimals (23.976); otherwise derived from step (whole numbers)
                        "tooltip": "Frame rate (frames per second), decimals allowed (e.g. 23.976, 29.97). Type it, or connect it from another node.",
                    },
                ),
                "frames": (
                    "INT",
                    {
                        "default": 120,
                        "min": MIN_FRAMES,
                        "max": MAX_FRAMES,
                        "step": 1,
                        "tooltip": "Number of frames. Type it, or connect it from another node.",
                    },
                ),
                "calculate": (
                    FIELDS,
                    {
                        "default": "frames",
                        "tooltip": "Which value is calculated from the other two. Switches by itself: "
                        "editing a field makes the least recently edited other field the calculated one.",
                    },
                ),
                "frame_rule": (
                    RULE_CHOICES,
                    {
                        "default": "off",
                        "tooltip": "Frame counts the video model accepts (step x k + offset). A preset fills "
                        "frame_step / frame_offset; custom uses the typed values.",
                    },
                ),
                "frame_step": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": MAX_STEP,
                        "step": 1,
                        "tooltip": "The step of the frame rule (the 4 in 4n+1). 0 or 1 = no rule. "
                        "Used only when frame_rule is custom.",
                    },
                ),
                "frame_offset": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": MAX_OFFSET,
                        "step": 1,
                        "tooltip": "The offset of the frame rule (the 1 in 4n+1). "
                        "Used only when frame_rule is custom.",
                    },
                ),
                "snap": (
                    SNAP_MODES,
                    {
                        "default": "nearest",
                        "tooltip": "Where an invalid frame count goes: the nearest valid count (ties go up), "
                        "the next larger one or the next smaller one.",
                    },
                ),
            },
        }

    def run(self, seconds, fps, frames, calculate, frame_rule="off", frame_step=0, frame_offset=0, snap="nearest"):
        mode = calculate if calculate in FIELDS else "frames"
        snap = snap if snap in SNAP_MODES else "nearest"
        step, offset = resolve_rule(frame_rule, frame_step, frame_offset)
        r = compute_values(seconds, fps, frames, mode, step, offset, snap)
        texts = (format_number(r["seconds"]), format_number(r["fps"]), str(r["frames"]))
        rule = f"{step}k+{offset} {snap}" if step else "no frame rule"
        requested = format_number(r["requested_frames"])
        moved = requested != texts[2]
        print(
            f"{NAME} {texts[0]} s x {texts[1]} fps = {texts[2]} frames "
            f"({mode} calculated, {rule}{f', requested {requested}' if moved else ''})"
        )
        info = {
            "seconds": texts[0],
            "fps": texts[1],
            "frames": texts[2],
            "calculated": mode,
            "rule": rule,
            "requested": requested,
        }
        return {"ui": {"frame_calc": [info]}, "result": (r["seconds"], r["fps"], r["frames"]) + texts}


NODE_CLASS_MAPPINGS = {
    "MykeeVideoFrameCalculator": MykeeVideoFrameCalculator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MykeeVideoFrameCalculator": "Mykee Video Frame Calculator",
}
