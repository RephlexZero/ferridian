# Choosing a Shader Pack

Open **Options → Video Settings → Shader Packs…**. The button is at the top
of the list. You can also press **J** in game, or use the configure button
in Mod Menu.

The screen lists every pack in your game directory's `ferridian/packs/`
folder, with its name, version, authors and a one-line description. The
pack in use is marked **Active**. If something is wrong with a pack, the
red line under its name says what (for example "no built post chain", or
"no resourcepack/"). The line under the title says what is running right
now, or why the world looks vanilla.

- **Click a pack, then Apply or Done** to switch to it. You do not need to
  restart. The game reloads its resources once, which is the same short
  loading screen as changing a resource pack. Double-clicking a pack also
  switches and closes the screen.
- **Shaders: ON/OFF** switches all shaders off (vanilla) and back on.
  **K** does the same in game.
- **Shader Options…** opens the selected pack's settings. See
  [Shader options](options.md).
- **Open Packs Folder** opens `ferridian/packs/`. Put a new pack there and
  reopen the screen.

Your choice is remembered in `ferridian/ferridian.properties`.

## What a pack folder looks like

A Ferridian pack is a **folder**, not a zip:

```
ferridian/packs/
├── mypack/
│   ├── pack.toml          # name, author, description, options
│   ├── resourcepack/      # geometry shaders (terrain, sky, shadows, ...)
│   │   └── pack.mcmeta
│   └── build/             # the compiled post-processing chain
│       └── manifest.toml
└── mypack.txt             # your options for mypack (written by the game)
```

`build/` is what `packc build` produces from the pack's source. Pack
authors ship it in the folder so players need no compiler. A pack can have
only `resourcepack/` (geometry only) or only `build/` (post-processing
only). A pack with neither is listed but cannot be used.

## When a pack is broken

A broken pack never crashes the game.

- If a pack's **geometry shaders** fail to compile, the game unloads them
  and goes back to vanilla shaders. A red toast tells you so, and the pack
  screen shows the error. Your other resource packs stay as they were.
  After the pack is fixed, press **R** (reload) or F3+T to try it again.
- If a pack's **post-processing chain** fails to load, the frame is shown
  without it, and a toast says so. The geometry shaders keep running.

Pack authors get the full compiler output in the game log. The toast and
the pack screen only say what happened and what to do next.
