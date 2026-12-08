//! Compiled pack artifacts ship a decoded texture as a small raw container
//! (magic + header + RGBA8 bytes); the engine re-parses it at load time the
//! same way it re-reflects SPIR-V, because a pack artifact is untrusted
//! input. Fuzz the container parser: it must reject garbage, never panic or
//! allocate unboundedly.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = ferridian_pack_format::texture::decode(data);
});
