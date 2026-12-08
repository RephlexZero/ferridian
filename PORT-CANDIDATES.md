# Port candidates — licence survey for the v1 pack port

**Author:** Jake (research pass) · **Date:** 2026-09-20 · **Supersedes:** `overhaul.md` §6's candidate table
**Every licence below was read at its primary source on 2026-09-20.** URLs and commits are recorded inline.

---

## 1. The decision, up front

`overhaul.md` §6 picked **Photon** for the v1 port and gated it on written permission from
sixthsurge — M4's exit criteria still say "permission secured", and the README's last
follow-up line is still "Photon port permission outreach (human task)". That gate is now
withdrawn: we are not pursuing Photon, and we want a pack whose licence *already* grants
what a port needs, with no email in the critical path.

**Recommendation: [Revelation](https://github.com/HaringPro/Revelation) by HaringPro, under
Apache-2.0.** It is the only candidate in this survey that is simultaneously (a) under a
standard OSI licence with no bolted-on conditions, (b) technically ambitious enough that
porting it actually proves something about the engine, and (c) under *the same licence as
one arm of Ferridian's own dual licence*, so the port needs no new licensing story at all.

**Runner-up: [Alpha Piscium](https://github.com/Luna5ama/Alpha-Piscium) by Luna5ama, under
GPL-3.0-only.** Technically it is the closest thing in the ecosystem to the engine thesis in
§1 — it ships ReSTIR-based screen-space GI and ReBLUR denoising, which is literally the
feature list we wrote down as our differentiator — but strong copyleft on the pack tree is a
real complication, not a footnote, and §5 is discussed below rather than waved at.

### Two corrections to §6 that fall out of this survey

1. **Bliss is not the permission-light fallback.** §6 records "Chocapic13 licence permits
   modification with credit — most permissive of the majors". That is no longer true, and
   arguably never was in a form we could use. On **2026-01-21**, commit
   [`81e403ed3`](https://github.com/X0nk/Bliss-Shader/commit/81e403ed3) replaced Bliss's
   47-line Chocapic13 permissions text with exactly one line: `© 2020 Chocapic13. All rights
   reserved.` Chocapic13's own CurseForge page reads "All Rights Reserved" to match. Even the
   *old* text was unusable for us — see §4.12. **Bliss is off the list.**

2. **Photon's licence is not what §6 describes, and Photon was MIT until January 2025.** §6
   records an "anti-competing-fork clause". The explanatory sub-bullet containing that
   phrase was removed in the 2025-06-21 rewording; the operative restriction that remains is
   about *distribution platforms*, not forks. More interestingly, Photon's `LICENSE` was
   plain **MIT** until commit
   [`2f54e66bb`](https://github.com/sixthsurge/photon/commit/2f54e66bb) (2025-01-10)
   relicensed it. See §4.11 — the MIT-era snapshot is a trap worth naming explicitly so
   nobody discovers it later and thinks it's a clever shortcut.

---

## 2. The bar a candidate has to clear

A "port" here is not a patch. The pack's GLSL becomes Slang, its `shaders.properties` and
OptiFine/Iris program model become Ferridian's declarative pass graph, and the whole thing is
compiled AOT by `packc`. That is an unambiguous derivative work of the original, so we need
three things from the licence, and "the author seems nice" is not one of them:

1. **Derivative works.** A right to modify that survives redistribution — not "modify for
   personal use", which is the single most common phrasing in this ecosystem and which grants
   us nothing.
2. **Redistribution of the derivative**, as part of or alongside Ferridian, including on the
   platforms people actually install shaders from.
3. **Terms we can live with next to MIT OR Apache-2.0** (`LICENSE-MIT`, `LICENSE-APACHE`).
   Copyleft is a complication to be reasoned about, not an automatic no. A clause forbidding
   the derivative from carrying *any other licence* is an automatic no, and one pack has
   exactly that.

Things that look like permission and are not: "free to download", "free to use in videos",
"modify for personal use", a friendly line on a CurseForge page, a green licence badge on
Modrinth. **Absence of a licence is not permission** — it is default copyright, which means
no rights granted, which means disqualified. Three packs in this survey are disqualified on
that ground alone.

**Method.** Licence text was read from the pack's own repository (`LICENSE` / `LICENSE.md` /
`License.txt`) or from the author's own distribution page, never from a third-party
aggregator, a wiki or memory. Where a pack has no repository, the author's own Modrinth or
CurseForge project metadata and body text is the primary source and is labelled as such.
Where a pack vendors third-party code, that code's own notices were checked separately —
which is where the most interesting finding in this document came from. No pack source has
been copied into this repository; everything below is a link, a licence quote, or a measured
fact about file counts.

**One caution about Modrinth badges.** Modrinth's licence field is a self-declaration by the
uploader, not a verified fact. `phoxel-pt` declares **Apache-2.0** on Modrinth while its
linked source repo [`Despatra/Photonified`](https://github.com/Despatra/Photonified) contains
no `LICENSE` file at all, and its name asserts descent from Photon, whose licence does not
permit that redistribution without written permission. Whatever the story there, it is a good
reminder: the badge is a claim, the repo file is the evidence, and we check the evidence.

---

## 3. Survey

Verdicts are about *our* use — porting to Slang and shipping the result with Ferridian — not
about whether a pack is nice, popular or well-made.

| Pack | Author | Licence (verified 2026-09-20) | Verdict | Ambition |
|---|---|---|---|---|
| **[Revelation](https://github.com/HaringPro/Revelation)** | HaringPro | **Apache-2.0** ([LICENSE](https://github.com/HaringPro/Revelation/blob/dev/LICENSE)) | ✅ **PORTABLE-WITH-CONDITIONS** | Compute-heavy deferred, atmospheric LUTs, volumetric clouds+fog, SSR, TAA, DOF, SH sky, DH/Voxy |
| **[Alpha Piscium](https://github.com/Luna5ama/Alpha-Piscium)** | Luna5ama | **GPL-3.0-only** (+ MIT for `scripts/`) | ✅ **PORTABLE-WITH-CONDITIONS** | ReSTIR SSGI + ReBLUR denoise, Unreal-style sky atmosphere, Nubis clouds, RTWSM shadows |
| **[Noble](https://github.com/BelmuTM/Noble)** | Belmu | **GPL-3.0-only** ([LICENSE.txt](https://github.com/BelmuTM/Noble/blob/master/LICENSE.txt)) | ✅ **PORTABLE-WITH-CONDITIONS** | Deferred + prepare/composite chain, TAAU, volumetrics, all three dimensions |
| **[Spectrum](https://github.com/zombye/spectrum)** | Zombye | **MIT** ([LICENSE](https://github.com/zombye/spectrum/blob/master/LICENSE)) | ✅ **PORTABLE** | Physically-motivated atmosphere/water/caustics; permanently "alpha", no compute |
| **[MakeUp Ultra Fast](https://github.com/javiergcim/MakeUpUltraFast)** | javiergcim / KDXavier | **LGPL-3.0-or-later** | ✅ **PORTABLE-WITH-CONDITIONS** | Deliberately cheap. Ships a "for developers" guide inviting derivatives |
| **[Escheridia](https://github.com/QuirkyPlague/Escheridia)** | QuirkyPlague | **MIT** | ✅ **PORTABLE** | Stylised, self-described WIP; modest pipeline |
| **[Glimmer](https://github.com/jbritain/glimmer-shaders)** | jbritain | **MIT** | ✅ **PORTABLE** | "Simple and performant" by design — proves little |
| **[Epoch](https://github.com/WoMspace/Epoch-Shader)** | WoMspace | **MPL-2.0** | ⚠️ **PORTABLE-WITH-CONDITIONS** | Lo-fi/vintage stylistic pack; last commit 2024-08 |
| **[Octray](https://github.com/BruceKnowsHow/Octray)** | BruceKnowsHow | **MIT** | ⚠️ **PORTABLE** (abandoned 2021) | Voxel ray tracing — narrow but genuinely hard |
| **[Super Duper Vanilla](https://github.com/Eldeston/Super-Duper-Vanilla)** | Eldeston | FlameRender Studios Licence 1.6 | ⚠️ **PORTABLE-WITH-CONDITIONS we should decline** | Vanilla-styled PBR; well built |
| **[Photon](https://github.com/sixthsurge/photon)** | sixthsurge | Photon Shaders Licence Agreement (custom) | ❌ **NOT PORTABLE** without permission | Excellent — §6's assessment stands |
| **[Bliss](https://github.com/X0nk/Bliss-Shader)** / **Chocapic13** | X0nk / Chocapic13 | `All rights reserved` since 2026-01-21 | ❌ **NOT PORTABLE** | Good look, old lineage |
| **[Complementary Reimagined / Unbound](https://github.com/ComplementaryDevelopment/ComplementaryReimagined)** | EminGT | Complementary Licence Agreement 1.7 | ❌ **NOT PORTABLE** | Huge; huge settings surface |
| **[Rethinking Voxels](https://github.com/gri573/rethinking-voxels)** | gri573 | Complementary **Agreement 1.3** (an older, laxer text) | ❌ **NOT PORTABLE** (parity clause + chain of title) | Voxel flood-fill coloured lighting; the best tech in that lineage |
| **Spooklementary**, **Allium**, **PixelCraft** | SpacEagle17, clorece | Complementary Licence (inherited) | ❌ **NOT PORTABLE** | Same clause, same answer |
| **BSL** | Capt Tatsu | Permission-only agreement (author's own page) | ❌ **NOT PORTABLE** | Legacy architecture |
| **SEUS** | Sonic Ether | `ALL RIGHTS RESERVED` (sonicether.com) | ❌ **NOT PORTABLE** | — |
| **Kappa / Nostalgia / Soft Voxels / Potato / UShader / Simplicissimus / FastPBR** | RRe36 | All Rights Reserved (author's Modrinth metadata) | ❌ **NOT PORTABLE** | Kappa is strong tech, irrelevant without a grant |
| **Sildur's Vibrant** | Sildur | "not allowed to edit, copy code, or redistribute" | ❌ **NOT PORTABLE** | — |
| **Shrimple** | Null (Joshua Miller) | `All Rights Reserved` | ❌ **NOT PORTABLE** | — |
| **Solas, Pastel, AstraLex, Insanity, Hysteria, Voyager, Opal, Exposa, DrDesten's, Stracciatella** | various | All Rights Reserved / custom, per author Modrinth metadata | ❌ **NOT PORTABLE** | not individually pursued |

---

## 4. Per-candidate detail

### 4.1 Revelation — HaringPro — **Apache-2.0** — ✅ PORTABLE-WITH-CONDITIONS

- **Source:** <https://github.com/HaringPro/Revelation> (default branch `dev`)
- **Licence read at:** <https://github.com/HaringPro/Revelation/blob/dev/LICENSE> on 2026-09-20
- **Version assessed:** commit `5e60af00b67f20f04075bacae30d295b1c496ac6` (2026-09-19) — the
  tip as of writing. The repo cuts no releases; it is shipped from GitHub, not Modrinth.
- **Licence history:** `LICENSE` was added in the repository's initial commit
  (`a75f65b4c`, 2024-06-01) and **has never been modified**. That is the cleanest history of
  any candidate here, and it matters — see Bliss and Photon for what the alternative looks
  like.

It is stock, unmodified Apache License 2.0 — the same text as our own `LICENSE-APACHE`. There
are no added conditions anywhere: the README's entire licence section is one sentence,
"Revelation is licensed under the [Apache License 2.0](./LICENSE)." Per-file headers agree
(`Copyright (C) 2026 HaringPro / Apache License 2.0`). There is **no `NOTICE` file**, so
Apache §4(d)'s notice-propagation requirement has nothing to propagate.

**Conditions we'd have to meet** (Apache-2.0 §4, all of them cheap and mechanical):
retain copyright/patent/attribution notices in the ported files; ship a copy of Apache-2.0
with the port; and **carry prominent notices stating that we changed the files** — which for
a GLSL→Slang rewrite is not a formality, it is an accurate description of what we did, and
`packc`'s pack manifest is the natural place to put it. We also get Apache's express patent
grant and its termination clause, which is strictly better than the bare-copyright position
every custom-licence pack leaves us in.

**Interaction with Ferridian's dual licence: none worth worrying about.** This is the crux.
We cannot relicense HaringPro's work as MIT — Apache-2.0 does not permit that — so the ported
pack tree would be Apache-2.0. But Ferridian is already offered as *MIT OR Apache-2.0*, so an
Apache-2.0 pack directory sits inside one arm of the licence we already ship. No new licence
appears in the repository, no compatibility matrix has to be drawn, and downstream users who
take the Apache option are unaffected. A `packs/revelation/` tree under Apache-2.0 next to an
MIT-or-Apache engine is an ordinary, boring arrangement — which is exactly what we want from
the legal layer, in the same spirit as §5's "commit only derived inventories" rule.

**The one real condition — the vendored AMD code must not be ported.** `shaders/ffx/` is a
copy of AMD's FidelityFX (FSR1 + SPD), used by `shaders/program/post/SR/Upscale.comp` and the
bloom downsample chain. It is **not** covered by Revelation's Apache-2.0, it carries AMD's own
`shaders/ffx/license.md`, and that document is internally inconsistent in a way that should
make us stay well clear:

> "The following license applies to all files except as noted below."
> "REDISTRIBUTION: Permission is hereby granted … to install, reproduce, copy and distribute
> copies of the Software, **in binary form only** … **No reverse engineering, decompilation,
> or disassembly of this Software is permitted.**"

The exception list that follows names DirectX sample and tooling files, which get MIT; the
GLSL files Revelation actually vendors are *not* on that list, so by the document's own
structure they fall under the binary-only default — yet each of those `.glsl` files carries an
in-file MIT header ("Permission is hereby granted, free of charge … without restriction").
That contradiction is AMD's, not HaringPro's, and it is not ours to resolve. Note the
contrast with Alpha Piscium below, which vendors the **2024** FidelityFX files that are
unambiguously MIT; Revelation vendors the **2025** ones, which is when AMD's SDK licence
turned binary-only.

Practically this costs us nothing. "Temporal upscaling as infrastructure" is an engine
primitive in `overhaul.md` §1, not something we want to inherit from a pack. **The port drops
`shaders/ffx/` and the two passes that use it, and the upscale/downsample steps come from the
engine.** That is a better architecture anyway, and it removes the question entirely.

Two smaller diligence notes: `shaders/lib/utility/ShaderFastMathLib.glsl` is Michal Drobot's
library under MIT (in-file, with Ubisoft/Guerrilla clearance noted) — fine under Apache
aggregation with its notice kept. And the star/moon binaries in `shaders/texture/`
(`starmap_2020_4k.bin`, `lroc_color_poles_srgb_1k.bin`) come from the NASA Scientific
Visualization Studio, credited in the README; NASA imagery is generally free to use with
attribution, but it is media rather than code and should be re-derived or re-credited
deliberately rather than copied along without thought.

**Ambition — this is the part that makes it the pick.** 241 shader files, ~26k lines. The
pipeline is genuinely modern and, crucially for us, *already compute-first*: `world0/` is
dominated by `.csh` compute passes, with a full deferred chain (`deferred1`…`deferred99`),
prepare/setup LUT generation, `program/atmosphere/MultiScatter.comp`, `program/clouds/`
(render + reconstruct), `program/diffuse/DiffuseIndirect.comp` and `Accumulate.frag`,
`program/specular/SpecularIndirect.frag` + `SpecularFilter.comp`, `VolumetricFog.frag`,
`post/TemporalAA.frag`, `post/DOF/` (prepare/gather/postfilter), `post/bloom/`, shadow passes,
and Distant Horizons + Voxy integration paths. That maps almost one-for-one onto the executor
surface we have already built — MRT, compute dispatch with storage images, per-pass sampler
filters, multi-pass scheduling — and it would *push* it, which is the point of a port. Settings
surface is moderate: ~162 options, ~507 lang entries. Comparable to Photon, nowhere near
Complementary's. Actively developed: three commits in the ten days to 2026-09-19.

### 4.2 Alpha Piscium — Luna5ama — **GPL-3.0-only** — ✅ PORTABLE-WITH-CONDITIONS (runner-up)

- **Source:** <https://github.com/Luna5ama/Alpha-Piscium>, also on
  [Modrinth](https://modrinth.com/shader/alpha-piscium) (which declares `GPL-3.0-only`)
- **Licence read at:** <https://github.com/Luna5ama/Alpha-Piscium/blob/main/LICENSE> on 2026-09-20
- **Version assessed:** `main` as of 2026-09-09; `LICENSE` added in the initial commit
  (`041fc925a`, 2024-05-01) and never changed.
- Stock GNU GPL v3. The README states the split precisely: *"Files under the `scripts`
  directory are licensed under the MIT License. All other files are licensed under the GNU
  General Public License v3.0."*

The grant we need is unambiguous — GPL-3.0 §5 permits derivative works and §4–6 permit their
distribution. The condition is the famous one: **the derivative must also be GPL-3.0, with
corresponding source offered.**

**Interaction with MIT/Apache, stated plainly.** The ported pack tree would have to be
GPL-3.0. Ferridian's engine would not — the strongest argument is that a compiled pack
artifact is *data the engine loads at runtime* (and we already treat it as untrusted input:
`engine::pack::PackWatcher` consumes generations, `engine::exec` re-reflects modules), which
is mere aggregation, not a combined work. I think that argument is right. I also think it is
an argument, and arguments are what you have instead of certainty. Two concrete things would
have to be held to: (i) a hard boundary so no ported GPL shader code drifts into
`crates/` or into `packs/reference/`'s shared includes — the moment a Slang `common.slang`
serves both, the aggregation story weakens; and (ii) shipping the port's Slang source
alongside any binary artifact, which `packc serve`/`build` makes natural but which does mean
the pack can never be shipped SPIR-V-only. Note also that Apache-2.0 → GPL-3.0 is one-way
compatible, so if we ever wanted to share code between a Revelation port and an Alpha Piscium
port, it could only flow in that direction.

**Third-party hygiene is excellent** and worth calling out as a positive signal: a
`licenses/` directory shipping ACES, Apache-2.0, BSD-3-Clause, GPL-3.0 and MIT texts, and
in-file attributions naming Inigo Quilez, Epic Games, Intel, Sony Interactive Entertainment,
Pascal Gilcher, Alegruz, Benjamin Wrensch, and — notably — *"GPL v3.0 License. Copyright (c)
2025 Belmu"*, i.e. code from Noble, which is consistent with its own GPL. Its vendored
FidelityFX under `shaders/techniques/ffx/` carries the **2024 AMD headers with a full MIT
grant** ("to deal in the Software without restriction"), which is the clean version of the
problem Revelation has.

**One genuinely novel caveat**: the README carries an *"AI / LLM Code Disclosure & Compliance
Notice"* stating the codebase incorporates LLM-generated or LLM-assisted components. That is
honest of the author, and it is also a wrinkle — a copyleft grant is only as strong as the
licensor's copyright in the thing being licensed, and the copyright status of machine-generated
code is unsettled in several jurisdictions. It does not make the pack *less* safe to port than
an all-rights-reserved pack; it does mean the GPL obligations we would take on may cover
material whose ownership is less crisp than the licence implies. Flagging, not resolving.

**Ambition: the highest in the survey, and the closest to our own thesis.** 368 shader files,
~35k lines. The README's feature list reads like `overhaul.md` §1 written by someone else:
ReSTIR-based screen-space GI with ReBLUR denoising, Unreal-style sky-atmosphere rendering with
epipolar sampling, Nubis volumetric clouds, and Rectilinear Texture Warping shadow maps. If
the goal were purely "prove the engine on the hardest real pack in the ecosystem", this is the
answer, and the only reason it is the runner-up is §5.

### 4.3 Noble — Belmu — **GPL-3.0-only** — ✅ PORTABLE-WITH-CONDITIONS

- **Source:** <https://github.com/BelmuTM/Noble> · **Licence:**
  <https://github.com/BelmuTM/Noble/blob/master/LICENSE.txt>, read 2026-09-20
- **Version assessed:** `master` at `b82a5fb19` (2026-09-16). `LICENSE.txt` last touched
  2022-02-11; stock GPL-3.0 text, and Modrinth's metadata agrees (`GPL-3.0-only`).
- README: *"Noble will always remain **free and open source**. I started this project to
  learn computer graphics and have fun, I do not want to monetize it."*

Same copyleft analysis as Alpha Piscium, so the same conditions apply. 404 shader files,
~15k lines; `programs/` splits into prepare/gbuffers/deferred/composite/post with TAAU, and
it covers all three dimensions (`world-1`, `world0`, `world1`), which Revelation does not do
as thoroughly. It is a mature, well-regarded pack and a perfectly reasonable third choice; it
is behind Alpha Piscium on raw technical reach and behind Revelation on licence simplicity, so
it does not win on either axis.

One thing to be aware of but not alarmed by: the README offers *"paid, more engineered
versions of Noble"* on Patreon. The GPL applies to what is in the public repository — that is
what we would port, and that is what the licence file governs. We would want to be sure we are
not accidentally working from a Patreon build.

### 4.4 Spectrum — Zombye — **MIT** — ✅ PORTABLE

- **Source:** <https://github.com/zombye/spectrum> · **Licence:**
  <https://github.com/zombye/spectrum/blob/master/LICENSE>, read 2026-09-20
- Stock MIT, `Copyright (c) 2017-2018 Jacob Eriksson`. Licence last touched 2018-12-20; the
  pack itself is still being committed to (`a1328f03b`, 2026-08-19).

The cleanest grant in the entire survey — MIT permits everything we need with only notice
retention as a condition, and MIT slots into Ferridian's dual licence without a thought. If
licence purity were the only axis, this wins outright.

It is not the pick because of the second half of the test. Spectrum is 207 shader files /
~16k lines, has been self-described as "in alpha" since forever, and its README still names
*OptiFine 1.13.2 HD U E5* as the requirement. Zombye's atmosphere, water and caustics work is
genuinely respected, but there are no compute passes to port, the program set is an older
OptiFine-shaped pipeline, and the visible result would not carry a "flagship tier" claim
(`overhaul.md` §2). It is, however, an excellent **reference and fallback**: if a port has to
happen with zero licence friction and zero conversation, this is the one that needs nothing
from anybody.

### 4.5 MakeUp Ultra Fast — javiergcim / KDXavier — **LGPL-3.0-or-later** — ✅ PORTABLE-WITH-CONDITIONS

- **Source:** <https://github.com/javiergcim/MakeUpUltraFast> · **Licence:**
  <https://github.com/javiergcim/MakeUpUltraFast/blob/master/LICENSE>, read 2026-09-20 —
  stock GNU LGPL v3. [Modrinth](https://modrinth.com/shader/makeup-ultra-fast-shaders)
  declares `LGPL-3.0-or-later` to match. Active (`master`, 2026-09-18), 12.7M downloads.

Worth including because it is the only *major-traffic* pack under a standard copyleft licence,
and because the author goes out of his way to invite exactly what we want to do. The repo
ships `ForDevelopers.EN.md`, which opens: *"It is my desire that MakeUp can be used as a basis
for creating more and better shaders, which is why I am writing this explanatory text about
the source code."* That is as close to an engraved invitation as this ecosystem produces, and
LGPL's weaker copyleft is a softer version of the Alpha Piscium boundary problem.

It loses on ambition, by design. The pack's entire pitch is quality-per-frame-time on weak
hardware; porting it would demonstrate that Ferridian can run a modest pack, which is not the
thing we need demonstrated. Keep it on the list as the "friendly author, easy licence, low
ceiling" option.

### 4.6 Escheridia — QuirkyPlague — **MIT** — ✅ PORTABLE

- **Source:** <https://github.com/QuirkyPlague/Escheridia> · **Licence:**
  <https://github.com/QuirkyPlague/Escheridia/blob/main/LICENSE>, read 2026-09-20 — stock MIT,
  `Copyright (c) 2025 jrwilliamson`. Modrinth agrees (`MIT`).
- Clean grant, no conditions beyond notice retention. Self-described "very work in progress";
  last push 2026-04-25. A stylised fantasy look rather than a deep pipeline. Fine licence,
  not enough pack.

### 4.7 Glimmer — jbritain — **MIT** — ✅ PORTABLE

- **Source:** <https://github.com/jbritain/glimmer-shaders>, MIT, actively committed
  (2026-09-19). Verified on GitHub 2026-09-20.
- Explicitly "designed to be simple and performant". Porting it proves the toolchain works and
  nothing else. Noted mainly because jbritain is one of the few authors with a *permissively*
  licensed pack who is also actively building for the new pipeline — his `glint-aperture`
  is a port of his own pack to Iris' Aperture. That makes him an interesting person for the
  §7/M4 "recruit one marquee pack author" play, independently of whether we port Glimmer.
  (His other packs — `visual-vibrance`, `glint-shaders` — are *not* under a standard licence;
  don't assume MIT carries across an author's repos. `ebin-resurrected` is AGPL-3.0-only.)

### 4.8 Epoch — WoMspace — **MPL-2.0** — ⚠️ PORTABLE-WITH-CONDITIONS

- **Source:** <https://github.com/WoMspace/Epoch-Shader> (upstream now at
  `git.lighthope.ca/WoMspace/epoch` per its Modrinth page) · **Licence:**
  <https://github.com/WoMspace/Epoch-Shader/blob/main/LICENSE>, read 2026-09-20 — stock
  Mozilla Public License 2.0. Modrinth agrees (`MPL-2.0`).
- MPL-2.0 is *file-level* copyleft: modified MPL files stay MPL and their source must be
  offered, but they can sit in a larger work under other terms. That is the most
  Ferridian-shaped copyleft available, and it would be an interesting pick — except the pack
  is a deliberately lo-fi/vintage stylistic piece and the GitHub mirror's last commit is
  2024-08-21. Right licence, wrong pack.

### 4.9 Octray — BruceKnowsHow — **MIT** — ⚠️ PORTABLE (abandoned)

- **Source:** <https://github.com/BruceKnowsHow/Octray>, MIT per GitHub, verified 2026-09-20.
  Last push 2021-08-18.
- An experimental voxel-raytraced pack. Historically important and under a clean licence, but
  five years stale and narrow in scope. Listed for completeness and because it is a legitimate
  source of *technique* reference under MIT if we ever want voxel GI prior art we can actually
  read and reuse.

### 4.10 Super Duper Vanilla — Eldeston — FlameRender Studios Licence 1.6 — ⚠️ conditions we should decline

- **Source:** <https://github.com/Eldeston/Super-Duper-Vanilla> · **Licence:**
  <https://github.com/Eldeston/Super-Duper-Vanilla/blob/master/LICENSE>, read 2026-09-20 —
  "FlameRender (C) Studios License, Version 1.6, November 8, 2024".

This one is genuinely close, which is why it is in the survey rather than the reject pile.
§1.4 does grant derivative redistribution:

> "1.4. Users are allowed to redistribute this project as the modified version under the
> following conditions: a. The modified version uses the same license as this project.
> b. The modified version does not use "Super Duper Vanilla" in its name. c. The modified
> version includes a copy of this license and copyright notice. d. The project and its author
> are visibly credited…"

So: derivative works yes, redistribution yes, attribution and a naming restriction we could
live with. The problem is **1.4.a** — the port would have to be under the FlameRender licence,
a bespoke non-standard licence, inside a repository that is otherwise MIT OR Apache-2.0. That
is a third licensing regime we would be importing permanently. And **3.3** is the dealbreaker:

> "3.3. This license and its terms are subject to change and review at any time by this
> project's author."

We would be building on terms the other party can rewrite unilaterally, which is precisely the
dependency we set out to eliminate by dropping the Photon permission gate. Verdict: the grant
exists, the conditions are ones we should decline.

### 4.11 Photon — sixthsurge — custom — ❌ NOT PORTABLE without permission (and a trap to name)

- **Source:** <https://github.com/sixthsurge/photon> · **Licence:**
  <https://github.com/sixthsurge/photon/blob/main/LICENSE>, read 2026-09-20. Current text is
  "Photon Shaders License Agreement", `Copyright © 2021-2025 Benjamin Stott ("SixthSurge")`,
  as reworded in `f25d834c5` (2025-06-21). Repo tip `15458c093` (2026-07-26). Modrinth links
  to this same file.

The operative clauses:

> "All rights reserved unless otherwise explicitly stated."
> "Modify Photon Shaders for personal use."
> "Redistribute modified or unmodified portions of Photon Shaders with the following
> exceptions: **You may not redistribute Photon Shaders or derivative works on platforms that
> provide direct or indirect monetary compensation to creators (e.g. Modrinth, CurseForge)
> without my explicit written permission.**"

Two things §6 got slightly wrong and one it got right. Wrong: the "anti-competing-fork"
rationale it quotes was an explanatory sub-bullet that no longer exists after the June 2025
rewording; and the modification grant is narrower than "modification OK" — it says *personal
use*, which sits in unresolved tension with the redistribution bullet that follows it. Right:
**the conclusion.** A port shipping on Modrinth or CurseForge needs sixthsurge's written
permission, full stop. That gate is exactly what we are removing.

**The trap.** Photon's `LICENSE` was plain **MIT** until commit
[`2f54e66bb`](https://github.com/sixthsurge/photon/commit/2f54e66bb) (2025-01-10), whose diff
replaces the MIT text wholesale. Commit `26c2906ee02cc484359b835fba6993d443d45966` is its
parent and therefore the last MIT-licensed state of the tree. An MIT grant, once made, is not
retractable for the code it was made over, so a January-2025 Photon snapshot is arguably
forever MIT-licensed. **We should not do this.** It would mean shipping a port built on a
licence the author has visibly and deliberately moved away from, in the exact community whose
goodwill `overhaul.md` §6 identifies as worth more than the port itself — "legal exposure +
community goodwill damage in the exact community we need to court". Recording it here so the
discovery is made once, in writing, with the answer attached, rather than rediscovered later
as a bright idea.

### 4.12 Bliss / Chocapic13 — X0nk / Chocapic13 — ❌ NOT PORTABLE (this is the §6 correction)

- **Source:** <https://github.com/X0nk/Bliss-Shader> (default branch `Stable`) · **Licence:**
  <https://github.com/X0nk/Bliss-Shader/blob/main/LICENSE.md>, read 2026-09-20.
- **Current licence text, in its entirety:** `© 2020 Chocapic13. All rights reserved.`
- **Modrinth** declares `LicenseRef-All-Rights-Reserved` for
  [bliss-shader](https://modrinth.com/shader/bliss-shader), pointing at that same file.
- **Chocapic13's own CurseForge page** for the base pack likewise states "All Rights Reserved".

`overhaul.md` §6 lists Bliss as the fallback on the strength of "Chocapic13 licence permits
modification with credit". That was true of the text Bliss carried until **2026-01-21**, when
commit [`81e403ed3`](https://github.com/X0nk/Bliss-Shader/commit/81e403ed3) — which is also the
tip of the `Stable` branch — deleted all 47 lines of Chocapic13's permissions text and replaced
them with the single reservation above. Read at face value, Bliss today grants nothing.

And the old text would not have saved us either, which is the more important half of the
correction. Among its conditions: derivative packs must be named `"-Name- (Chocapic13' Shaders
edit)"`; downloads on Minecraft websites "must redirect to the download link given in the
shaderpack's official thread"; and, fatally, *"The rules of modification and sharing have to be
same as the one here … you cannot make your own rules, you can only choose if you allow
redistribution."* That is a viral, non-standard, MIT/Apache-incompatible licence with a
mandatory naming scheme and a distribution-channel restriction. §6's "most permissive of the
majors" was true only relative to a field of all-rights-reserved packs — it was never
permissive in the sense our three-part test means. **Bliss should be struck from §6 as a
fallback.**

### 4.13 Complementary Reimagined / Unbound — EminGT — ❌ NOT PORTABLE (and the Complementary-derived family, incl. Rethinking Voxels)

- **Source:** <https://github.com/ComplementaryDevelopment/ComplementaryReimagined> ·
  **Licence:** <https://github.com/ComplementaryDevelopment/ComplementaryReimagined/blob/main/License.txt>,
  read 2026-09-20 — "Complementary License Agreement 1.7".

Unusually, this licence *does* grant derivative redistribution (§1.3) — so it is not the flat
refusal §6 assumed. It fails on conditions instead, and one of them is decisive for us:

> "1.3.e. The Modified Pack must not have any other license agreements or terms other than
> this agreement, **regardless of how much new code has been added to the Modified Pack**."

A ported pack shipped with Ferridian could not carry MIT, Apache-2.0, or anything else. That
is flatly incompatible with this repository, and no amount of rewriting into Slang changes it.
Two further conditions would also bite: §1.3.d requires the modified pack to "look noticeably
different from the Original Pack in multiple common gameplay scenarios" — the opposite of a
parity port, which is the whole point of M4's "parity screenshots vs Iris/OpenGL reference
goldens" — and §1.3.c forbids the word "Complementary" plus requires ≥3 characters of name
difference. §2.1 closes everything else: anything not explicitly granted "should be treated as
'All Rights Reserved'".

The Complementary-derived family inherits the agreement — **Spooklementary** and **PixelCraft**
(SpacEagle17), **Allium** (clorece) — and falls with it.

**Rethinking Voxels is a distinct case and deserves its own paragraph**, because it is the most
interesting pack in that lineage technically and because assuming it carries 1.7 would be
wrong. Its licence file
(<https://github.com/gri573/rethinking-voxels/blob/main/License.txt>, read 2026-09-20) is
**"Complementary Agreement 1.3"** — an older, materially laxer text. It has **no 1.3.e**: the
"must not have any other license agreements" clause simply does not exist in this version, and
neither does 1.7's "significant amount of human-written code" requirement. Its §1.3 asks only
for visible credit, that "This agreement file must still be left inside the Modified Pack
without any changes being made to it", a ≥3-character name difference with no "Complementary"
in the name, and:

> "1.3.d. The Modified Pack must look noticeably different from The Pack in multiple common
> gameplay scenarios that must include daytime overworld visuals, regardless of the setting or
> variable changes in the Modified Pack and/or The Pack."

That single clause is still fatal to *our* use, because M4's exit criterion is explicitly
**parity** screenshots against an Iris/OpenGL reference. A port that is required by licence to
look noticeably different from the original cannot demonstrate that the engine reproduces the
original. On top of that sits a chain-of-title problem we would have to resolve and cannot:
Rethinking Voxels is a modified pack of Complementary, which is itself derived from BSL, whose
author grants nothing without written permission. gri573 can only pass on rights he actually
holds, and reconstructing that chain through two upstream custom licences is not diligence we
can complete from the outside. **NOT PORTABLE**, for reasons worth writing down rather than
inheriting.

### 4.14 BSL — Capt Tatsu — ❌ NOT PORTABLE

- **Primary source:** the author's own project page,
  <https://modrinth.com/shader/bsl-shaders> (read 2026-09-20). Modrinth metadata:
  `LicenseRef-All-Rights-Reserved`, no licence URL. The "AGREEMENT" section of the author's own
  description reads: allowed to *"Modify the shaderpack for personal use"* and *"Publish your
  heavily modified version of the pack **with my permission**"*; not allowed to *"Redistribute
  the shaderpack without my permission"*.
- Personal-use modification plus permission-gated publication. No derivative-redistribution
  grant. §6's ❌ stands, for a slightly more specific reason than "restrictive custom licence".
- `bitslablab.com` returned HTTP 521 on 2026-09-20, so the author's own site could not be read;
  the Modrinth project page carries the same agreement text and is authored by the same
  account, which is sufficient here.

### 4.15 SEUS — Sonic Ether — ❌ NOT PORTABLE

- **Primary source:** <https://www.sonicether.com/seus/>, read 2026-09-20. The only rights
  statement on the page is `COPYRIGHT © 2018 SONIC ETHER. ALL RIGHTS RESERVED.` No licence
  file, no grant. Default copyright; disqualified.

### 4.16 RRe36's packs (Kappa, Nostalgia, Soft Voxels, Potato, UShader, Simplicissimus, FastPBR) — ❌ NOT PORTABLE

- **Primary source:** the author's own Modrinth projects (read 2026-09-20), every one of which
  declares `LicenseRef-All-Rights-Reserved` with no licence URL — e.g.
  <https://modrinth.com/shader/kappa-shader>, <https://modrinth.com/shader/nostalgia-shader>.
  The project descriptions contain feature lists and requirements but no permissions section
  at all.
- `rre36.com/legal/` returned 404 on 2026-09-20, so no separate terms document was reachable.
  The author-declared metadata on his own distribution channel is unambiguous regardless, and
  absence of a grant is not a grant. Kappa is a technical loss — SSPT, TAAU, volumetrics — and
  entirely unavailable to us.

### 4.17 Sildur's Vibrant — Sildur — ❌ NOT PORTABLE

- **Primary source:** <https://modrinth.com/shader/sildurs-vibrant-shaders>, read 2026-09-20.
  Metadata `LicenseRef-All-Rights-Reserved`; the author's own "Permissions" section: *"You are
  not allowed to edit, copy code, or redistribute this shaderpack under a different name or
  claim it as yours."* Explicit refusal of both rights we need.

### 4.18 Shrimple — Null (Joshua Miller) — ❌ NOT PORTABLE

- **Source:** <https://github.com/Null-MC/Shrimple> · **Licence:**
  <https://github.com/Null-MC/Shrimple/blob/main/LICENSE>, read 2026-09-20. The file's entire
  operative content is `All Rights Reserved` / `Copyright (c) 2023 Joshua Miller`, followed by
  a warranty disclaimer. No grant of any kind.
- Worth a note for a different reason: the same author's older
  [Arc-Shader](https://github.com/Null-MC/Arc-Shader) and
  [CSM](https://github.com/Null-MC/CSM) *are* MIT on GitHub. Arc is superseded (`Arc-2`/`Arc-3`
  are unlicensed prototypes on the Aperture pipeline) but the CSM implementation is a clean,
  MIT-licensed, readable cascaded-shadow-mapping reference — as is
  [zombye/stable-CSM](https://github.com/zombye/stable-CSM) (MIT). Useful for our own
  `packs/reference` work regardless of which pack we port.

### 4.19 The remaining popular field — ❌ NOT PORTABLE, not individually pursued

Checked via each author's own Modrinth project metadata on 2026-09-20 and not investigated
further, because a declared All-Rights-Reserved or bespoke agreement from the author's own
distribution channel is enough to stop: **Solas** (Septonious), **Pastel**, **Insanity** and
**Hysteria** (ElocinDev, "AGNYA License"), **AstraLex** (LexBoosT), **Voyager** (6ix7even),
**Opal** (FENVEN), **Exposa** (MelodieCodes), **Reverie** (TheCMK), **DrDesten's** and
**Stracciatella** (DrDesten), **Tea**, **Pyvtron** ("Pyvton Copyright Claw License"),
**Simply Upscaled** and **Just Colored Lighting** (timetravelbeard). Also noted but not
pursued: **Bloop** (espen96) is CC-BY-NC-SA-4.0 and **Builders QOL** is CC-BY-NC-4.0 — the
NonCommercial clause makes both unusable for a project that may one day have any commercial
dimension, and NC is notoriously ill-defined at the edges; **Mellow**, **Miniature**,
**RenderPearl**, **PSX**, **Somber** and **Back to Basics** are MIT but are small
stylistic/vanilla-plus packs that would prove nothing about a flagship engine.

---

## 5. Recommendation

**Port Revelation (HaringPro), under Apache-2.0**, dropping `shaders/ffx/` and sourcing
upscale/downsample from the engine instead.

The reasoning, in order of weight:

1. **The licence question genuinely disappears.** Stock Apache-2.0, never amended since the
   repository's first commit, no added conditions, no `NOTICE` to propagate, and it is already
   one of the two licences this repository offers. There is no email to send, no relationship
   to depend on, and no clause anyone can rewrite later. That is the entire point of this
   exercise, and it is the one thing no other candidate delivers cleanly.
2. **The pack is worth porting.** 241 files, ~26k lines, compute-first, with a full deferred
   chain, atmospheric and cloud LUT generation, screen-space indirect diffuse and specular with
   temporal accumulation and filtering, volumetric fog, TAA, DOF and bloom. It exercises MRT,
   compute dispatch with storage images, per-pass filters, and deep multi-pass scheduling —
   all of which the executor already claims to do (§7/M3) and none of which has been stressed
   by anything larger than our own four-pass reference pack. A port that *hurts* is the useful
   kind.
3. **Bounded settings surface.** ~162 options / ~507 lang entries. §6's concern about
   "drowning in settings-surface" applies to Complementary, not to this.
4. **Actively maintained**, with commits in the week this was written, so an upstream exists to
   track rather than a fossil to fork.

**Runner-up: Alpha Piscium (GPL-3.0-only).** Better tech — ReSTIR SSGI, ReBLUR, Unreal-style
sky atmosphere, Nubis clouds, RTWSM — and it is the single best possible demonstration of the §1
thesis. It is second only because GPL-3.0 turns a clean structural fact (the pack is data the
engine loads) into an argument we would have to make and defend, and because it would impose a
permanent hard boundary between the ported tree and `crates/`. If the owner is comfortable with
that boundary and with shipping pack source always, the ordering flips.

**What would have to be true to switch:**

- **To Alpha Piscium:** a decision that the aggregation argument is acceptable, plus a
  commitment to keep GPL pack code out of `crates/` and out of `packs/reference`'s shared
  includes, and to always ship the Slang source next to any artifact. Also comfort with the
  LLM-provenance disclosure in its README.
- **To Noble:** same copyleft conditions, chosen instead if all-dimension coverage
  (`world-1`/`world0`/`world1`) matters more than Revelation's compute depth.
- **To Spectrum (MIT):** if absolute licence simplicity outranks visual ambition — the
  zero-friction option, at the cost of a pack that will not carry a flagship claim.
- **Back to Photon:** only if sixthsurge grants written permission after all. The MIT-era
  snapshot is not a substitute for that, and §4.11 explains why we should not treat it as one.
- **Away from Revelation:** if the AMD FidelityFX carve-out turns out to be load-bearing —
  i.e. if removing FSR1/SPD degrades the pack's look enough that the port stops being a fair
  demonstration. Worth a quick look before committing, though "the engine owns temporal
  upscaling" is our stated architecture anyway.

A further thought that is not a licence question: `overhaul.md` §8 values "recruit one marquee
pack author early" above the port itself. A permissive licence means we do not *need* to ask —
but it costs nothing to tell HaringPro what we are doing and offer collaboration, and doing so
from a position of "we already have the right to do this, we'd rather do it with you" is a
much better opening than a permission request. The same applies to Luna5ama and jbritain, who
are both shipping under standard licences and both actively building for the post-OpenGL
pipeline.

---

## 6. Caveat — read this one

**This document is licence research, not legal advice.** I am not a lawyer, and nothing here
is a legal opinion. What this document establishes is narrow and factual: what each licence
*says*, where that text lives, when it was last changed, and what it appears to permit on its
face. It does not establish that any particular port is lawful.

Several of the judgements above are genuinely arguable and a court might see them differently:
whether a compiled pack artifact loaded at runtime is "mere aggregation" under GPL-3.0;
whether a GLSL→Slang rewrite plus a pass-graph translation is a derivative work or, in places,
an unprotectable functional reimplementation; whether Photon's "modify for personal use"
narrows the redistribution bullet that follows it; and which of the two contradictory terms in
AMD's FidelityFX licence document governs the GLSL files Revelation vendors. Reasonable people
disagree about all four. Licences also change without notice — this survey found two packs
that had been relicensed since `overhaul.md` §6 was written, one of them in a direction that
invalidated §6's fallback entirely — so any of these conclusions can go stale.

**Before shipping a port, get a lawyer to confirm the specific plan** — the chosen pack, the
chosen licence, the exact distribution channels, and how the pack tree sits next to the
engine's MIT/Apache dual licence. That review should happen before the port is public, not
after. This repository already holds that line for Mojang's code (§5 item 5: commit only
derived inventories, never decompiled source); third-party pack code deserves the same
discipline, and the same conservatism when the answer is unclear.
