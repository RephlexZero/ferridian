# Installing Ferridian

Ferridian has two parts, and you need both:

- **The mod** (`ferridian-shim`), a Fabric mod for Minecraft 26.3. It adds
  the shader menus. It runs a pack's geometry shaders (terrain, sky,
  entities, the sun's shadow map) and passes camera state to the layer.
- **The Vulkan layer** (`libferridian_vk_layer.so`). It runs a pack's
  post-processing chain (ambient occlusion, bloom, light shafts,
  anti-aliasing) on each frame the game draws.

Minecraft has to run on its Vulkan renderer: `--graphicsBackend VULKAN`.
The layer cannot see an OpenGL frame.

## The easy way: a PrismLauncher instance

From a checkout of the repository:

```bash
mise install
ci/prism-setup.sh --instance=Ferridian
```

This creates or updates the Prism instance "Ferridian". It sets Minecraft
26.3 and Fabric Loader, links the built mod into `mods/`, and sets a launch
wrapper. The wrapper builds the layer and registers it with the Vulkan
loader, and adds the Vulkan arguments. Then press Launch in Prism. The
repository README ("Playing it yourself") explains what the wrapper does
and how to troubleshoot it.

## By hand

1. Install Fabric Loader 0.20.1 or newer for Minecraft 26.3. Put the
   shim jar (`shim/fabric/build/libs/fabric-0.1.0.jar`) in `mods/`. You do
   not need Fabric API.
2. Build the layer: `cargo build --release -p ferridian-vk-layer`.
3. Start the game with these environment variables:

   ```bash
   VK_ADD_LAYER_PATH=<dir holding VkLayer_FERRIDIAN_overlay.json>
   VK_INSTANCE_LAYERS=VK_LAYER_FERRIDIAN_overlay
   FERRIDIAN_LAYER_LIB=/path/to/libferridian_vk_layer.so
   ```

   The layer manifest is `crates/vk-layer/manifest/VkLayer_FERRIDIAN_overlay.json`.
   Point its `library_path` at the `.so`. `tools/lib/layer-env.sh` does
   exactly this for the dev scripts.
4. Add `--graphicsBackend VULKAN --renderDebugLabels` to the game's
   arguments.

Without the layer, the mod still runs a pack's geometry shaders. The
post-processing chain stays off, and its options are hidden from the
menu.

## NeoForge

The NeoForge build (`shim/neoforge`) loads on NeoForge 26.3.0.99 or newer.
It has the same Shader Packs screen, options and keys, and runs a pack's
post-processing chain through the layer. A pack's world shaders (terrain,
shadows, sky) work on Fabric only for now, so on NeoForge the world itself
looks vanilla, with the pack's post-processing on top. The geometry
options are hidden from the menu there.

## Next

[Choosing a pack](choosing-a-pack.md) · [Shader options and keys](options.md) ·
[Compatibility with other mods](compatibility.md)
