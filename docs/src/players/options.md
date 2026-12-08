# Shader Options and Keys

**Shader Packs… → Shader Options…** opens the settings of the selected
pack. The pack's author decides what is in this menu. The game builds it
from the pack's own files (see [The Options Menu](../pack-authors/options-menu.md)
if you write packs).

- **Profile** (if the pack has profiles, usually Low / Medium / High /
  Ultra) sets every option to one of the pack's presets. When your
  settings match no preset, it shows **Custom**.
- The **buttons below it** open the pack's option pages ("Lighting",
  "Post-processing", …). Hover over an option to see what it does, its
  default, and when a change takes effect.
- **Reset All** (on the main page) or **Reset Page** puts options back to
  the pack's defaults.
- **Apply** applies your changes and keeps the menu open. **Done** and
  **Esc** apply and close.

The menu leaves the world in focus behind it, so you can see each change.

**When a change shows.**

- Post-processing options (bloom, ambient occlusion, light shafts,
  anti-aliasing, …) change **at once**, while you drag the slider.
- Geometry options (sun brightness, shadows, water, debug views, …) are
  compiled into the shaders. They apply on **Apply** or **Done**, with one
  short resource reload.

Your settings are saved per pack in `ferridian/packs/<pack>.txt`. The file
holds only the values you changed. To reset one option, delete its line.
To reset all of them, delete the file.

## Keys

| Key | Action |
|---|---|
| **K** | Turn shaders on or off |
| **R** | Reload the selected pack from disk (after you edit or update it) |
| **J** | Open the Shader Packs screen |

They are under **Ferridian Shaders** in Options → Controls → Key Binds,
where you can change them. (Iris uses O to open its menu. In 26.3 vanilla
uses O for the friends list, so Ferridian uses J.)
