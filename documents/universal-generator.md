# Mykee Universal Generator

[← Back to the main README](../README.md)  ·  Category: `Mykee/Prompt`

Builds a prompt from a library of attribute lists. You pick values (eye
colours, hair styles, places, lighting, camera, style... anything), the node
collects them into a **recipe**, and turns the recipe into a comma-separated
tag list and, with an LLM, into a natural description.

## The library

Everything lives in `ComfyUI/user/default/Mykee Universal Generator/`:

```
library/<category>/<property>.json
library/<category>/<sub-category>/<property>.json
recipes/<recipe name>.json
_trash/            deleted categories, properties and recipes end up here
```

- **Category** = folder, at most two levels deep.
- **Property** = one JSON file, a list of values to pick from. Saved from
  the library window, its file name is always lower-case ASCII with
  underscores (`Bags, Belts & Other` -> `bags_belts_other.json`; accents and
  special characters are dropped); the display name keeps the text as typed.
  Folder (category) names keep their spaces.

The first time the node is used, a small starter library is copied there
from the pack. After that the folder is yours; the pack never overwrites it.
When a pack update brings new lists, you can copy them in by hand - see
[Updating the Universal Generator library](../README.md#updating-the-universal-generator-library-optional)
in the main README.

A property file:

```json
{
  "version": 1,
  "label": "Eye color",
  "type": "multi",
  "max": 2,
  "order": 20,
  "items": [
    {"id": "k3f9a1c2", "prompt": "green eyes", "label": "green"}
  ]
}
```

| Field | Meaning |
|---|---|
| `label` | Display name (default: the file name). |
| `type` | `single` (one value) or `multi`. |
| `max` | Most values in `multi` (0 = no limit). |
| `order` | Where the property goes in the prompt (lower = earlier). New recipe lines are inserted by it. |
| `scope` | `scene`: always goes to the Scene tab (setting, lighting, camera, style). `subject`: always goes to a person tab (body, clothing, pose, position). Empty: goes to the active tab. |
| `template` | Optional. Every picked value is written through it: `{value} skirt` turns `red` into `red skirt` (in the tags and for the LLM alike). Must contain `{value}`. A line edited by hand on the node is used as typed. |
| `source` | Optional, `<category>/<property>`: the property takes its values from that other list (its own `items` are not used). Handy for simple lists that only add a word, e.g. a colour list with `{value} hair` (for garments with several describing words use traits, below). One level only - the source list cannot have a source itself. Renaming or moving the source list (or its category) in the library window updates every property that uses it. |
| `trait` | `true`: the list (colours, prints, fabrics...) can be attached to other lists as a trait. It stays a normal list too. |
| `traits` | Paths of trait lists this "object" list takes (skirts, tops...), in word order. |
| `items[].traits_off` | Trait paths that do not fit one value (e.g. no fabric for jeans). |
| `items[].prompt` | The text that goes into the prompt. |
| `items[].label` | What the picker shows (defaults to the prompt; handy for a label in your own language). |
| `items[].id` | Keeps recipe lines attached to their value. Created automatically. |

You can edit these files by hand too; press ⟳ in the library window to
reload them.

## Traits: describing one thing with several lists

Instead of a separate list for every combination (green skirt, plaid skirt,
green plaid skirt...), keep the describing lists once and attach them:

1. On the describing lists (colours, prints, fabrics...) tick **Usable as
   trait** in the editor.
2. On the object list (skirts, tops...) add them under **Traits** with
   `+ add trait…`. ◀ ▶ set the word order (e.g. color, print, fabric - the
   value comes last).
3. In the value table every row has a switch per trait: switch off a trait
   that does not fit that value (crossed out = off).

Faster for many lists at once: open the trait list itself (e.g. Colors) in
the editor - with **Usable as trait** ticked it shows **Used by**: a
checklist of every other list, grouped by category (a category's own box
ticks all its lists, **All / None** work on the filtered lists). Tick the
lists that should take this trait, untick the ones that should not, and
**Save property** updates all of them. A newly attached trait goes to the
end of a list's word order (reorder it in that list's editor); lists that
already have the maximum of 12 traits are skipped and named in a message.
Unticking **Usable as trait** and saving takes the trait off every list
that used it (after a confirmation).

In the library window, ticking an object value opens its trait chips under
it (`Color: —`, `Pattern: —`...). Click one to pick: a single trait takes one
value, a multi trait several (joined with "and"); **Random** draws one with
the seed on every run; **None** leaves it out. Every ticked value has its
own traits, so two garments never share a colour by accident.

The recipe line becomes one phrase, e.g. `red and white plaid pleated
skirt` - one tag in the tags output, and `pleated skirt (color: red and
white; pattern: plaid)` for the LLM. Traits work in Fixed and Random from
checked modes (each ticked value keeps its traits); Random from all uses the
plain values. A trait list cannot have traits itself. Renaming or moving a
trait list in the window updates every list that uses it.

The starter library has `Colors/colors` and `Colors/patterns` marked as
trait lists, ready to be attached to your own object lists.

## Scene and persons

The recipe has a **Scene** tab that is always there (the picture as a whole)
and any number of **person** tabs (`+ Person`) - people, creatures, anything
that needs its own attributes. A picture without people simply has no
person tabs.

- Every person has a free-text **name** that the prompt uses as given: a
  description (`old man`, `young woman`, `elf with silver hair`) or a name
  with a description (`Hank, a tall man`). Two people of the same kind are
  fine - the name tells them apart.
- ◀ ▶ change the order of the persons (the prompt follows it), ⧉ duplicates
  a person with all its lines (handy when only a few things differ), ✕
  deletes it.
- Each tab has its own groups and its own Manual lines, and each person's
  random lines are drawn on their own: changing one person never changes
  another one's picks.
- The search box and the library window send to the **active tab**, except
  that `scene` properties always go to the Scene and `subject` properties
  need a person tab. The window's **Sending to** list switches the target
  tab (the node follows it).
- The `Subject` category of the starter library has Position (foreground,
  background, through a window...), Pose and Action - use them to place the
  persons in the picture.

Recipes saved before persons existed load as scene-only.

## The node

- **Search box**: type any word, click a result to add it to the recipe.
- **+ Browse**: opens the library window (below).
- **Load / Save / Reset all**: recipe files in the `recipes` folder. Reset
  all starts an empty recipe.
- **Recipe groups**: one per category, collapsible (▸/▾); ↺ clears the group.
  Lines move with ▲ ▼ (the order is the prompt's order) and go with ✕.
  - Click a fixed line to **edit it by hand**: it gets an `edited` mark and
    keeps your text; ⟲ restores the picked values.
  - A random line shows `random N of M` and the values drawn in the last run.
  - `source missing`: the library file was deleted or renamed outside the
    window; the line still works from the copy stored in the recipe.
- **Manual**: free text lines that are not in the library. The library
  window never touches them.
- **TAGS / PROMPT (last run)**: the outputs of the last run, with copy
  buttons.

The node's height follows its content. If you drag it taller (more room for
the `system_prompt` box), that extra height is kept.

## The library window

- **Left**: the category tree. `Library root`, a category or a property can
  be selected. **+ Category** creates a category in the selected top-level
  category (or at the top when the root is selected); **+ Property** creates
  a list in the selected category. Hover a category for ✎ (rename) and 🗑
  (move to `_trash`). The filter box searches categories, properties and
  values.
- **Middle (browse)**: tick the values. `single` properties work as a radio
  button. **Mode**:
  - `Fixed`: the ticked values.
  - `Random from checked`: draws from the ticked values.
  - `Random from all`: draws from every value of the property.
  - In random modes of `multi` properties, `count` sets how many are drawn
    (min-max).
- **Middle (Edit property)**: file name, display name, category (move),
  type, max, order and the list itself. The prompt column comes first; the
  label is copied from the prompt until you type your own. **Paste list**
  adds many values at once, one per line, optionally `prompt | label`.
  Values already in the list are skipped (also when they differ only in
  case, spacing or a trailing full stop/comma), and so are repeats inside
  the pasted text; the toast tells how many were skipped. Saving drops any
  duplicate rows typed by hand too. **+ Property** with the name of an
  existing list opens that list instead, ready for pasting.
  Duplicate and Move to trash are here too.
  **Template** and **Values from** set the two fields above; with Values
  from set, the value table is replaced by a note and the values are edited
  in the source list.
- **Right (Changes to send)**: what the recipe will get when you press
  **Send**: `+` added values, `−` removed values, `~` a changed setting (mode
  or count). The button shows the totals.

Send only writes the properties you changed. Manual lines, edited lines you
did not touch and lines whose library file is gone stay as they are. If you
change the ticks of an edited line, the hand edit is dropped (it no longer
matches the values).

## Inputs

| Input | Meaning |
|---|---|
| `use_llm` | On (default): the LLM writes the `prompt` output. Off: `prompt` is the tag list too, no clip needed. |
| `seed` | Drives the random lines and the LLM sampling. Same seed = same picks and same text. Set it to randomize for a new variation each run. |
| `max_length`, `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty` | LLM sampling. |
| `thinking`, `thinking_budget`, `template_mode`, `unload_after_run` | Same as in [Mykee Prompt Advanced](prompt-advanced.md). |
| `clip` (optional) | A generation-capable text model (e.g. from Load CLIP). |
| `output_mode` (optional) | `image prompt` (default): a description for an image model. `character card`: a roleplay-chat character card - see below. |
| `system_prompt` (optional) | Empty = built-in instruction. Type or connect your own; `{max_length}` is replaced with the token limit. |

## Outputs

| Output | Meaning |
|---|---|
| `tags` | Every value in recipe order, comma separated, duplicates dropped. With persons: the Scene tags, then one block per person that starts with the person's name, the blocks joined with ` BREAK `. |
| `prompt` | The LLM's description (it gets the scene and each person as separate blocks and is told never to move an attribute from one person to another), or the tag list when `use_llm` is off, no clip is connected or generation fails (a toast says why). |

## Character cards

With `output_mode` = `character card` the `prompt` output is a character
card for an LLM roleplay chat instead of an image prompt:

- one section per person, headed by its placeholder: `{{char}}` when there
  is one person, `{{char1}}`, `{{char2}}`, ... (in tab order) when there are
  several. The name on the person's tab is only information for the LLM -
  the card never prints it, it always uses the placeholder;
- a `Scenario` section from the Scene tab (setting, mood, and where the
  persons are and what they do).

The starter library's `Character` category (personality, speech style,
occupation) is meant for cards. Cards are longer than image prompts, so
raise `max_length` if the text gets cut. With `use_llm` off the output is a
plain card: one line per placeholder with its values, then the scenario.
The `tags` output is the same in both modes.

## Security

The HTTP routes of this node accept input from anyone who can reach the
ComfyUI server, so:

- names are checked against a strict whitelist (no `/ \ : * ? " < > |`, no
  `..`, no leading dot, no Windows device names), category paths are at most
  two names deep;
- every resolved path must stay inside `Mykee Universal Generator`, and
  symbolic links are refused;
- only `.json` files are written, and every JSON (library, recipe, workflow
  state) is schema-checked with size limits;
- delete only moves things into `_trash`.
