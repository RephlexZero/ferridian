# mc-shader-diff

Cross-version stability probe for `TIER3-ROUTES.md` §2.5/§2.6: does the
terrain vertex format, the terrain shader interface, its `#moj_import`
graph, or `RenderPipeline.Builder`'s API shape change between Minecraft
client jars? A structural SPIR-V/pipeline patch (Route 3a) is exactly as
fragile as whichever of those moves.

Point it at a set of client jars, oldest first:

```sh
tools/mc-shader-diff/compare-terrain.sh \
  1.21.8=path/to/minecraft-1.21.8-client.jar \
  1.21.10=path/to/minecraft-1.21.10-client.jar \
  1.21.11=path/to/minecraft-1.21.11-client.jar \
  26.2=path/to/minecraft-26.2-client.jar
```

Needs `unzip`, `sha256sum`, and a `javap` at least as new as the jar's class
file version (`mise exec -- javap` is used automatically when a `mise.toml`
with a pinned `java` is present — plain `javap` on an old JDK will refuse to
read a newer classfile). No network access, no jar downloads.

It diffs consecutive labels pairwise and reports, per transition: whether
`terrain.{vsh,fsh}` changed at all (checksum), whether the change was
interface-only or a body-only edit (declaration-line diff vs. full-file
diff), and whether `RenderPipeline$Builder`'s method signatures changed —
that class has kept its real name in every jar this tool has been run
against, obfuscated or not, so it's a reliable generic API-shape check.

It does **not** guess which obfuscated class is `DefaultVertexFormat` or
`RenderPipelines` for an obfuscated jar; it prints a best-effort candidate
(the class most heavily cross-referencing `VertexFormat$Builder`, and the
class containing the literal `core/terrain`) and tells you the `javap -c`
command to confirm it by hand. Guessing that mapping wrong would produce a
false stability verdict, which is worse than leaving it manual.

Standing repo rule: this script's own output (extracted shader text, `javap
-c` disassembly) is written to a scratch directory outside the repo and is
meant for local reading only — never paste it into a committed doc. Only
checksums, counts, and short declaration lines (identifier/type facts) are
safe to quote back; see `TIER3-ROUTES.md`'s own §2 for the style.
