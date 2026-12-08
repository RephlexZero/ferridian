//! Shared by the layer's integration tests: each test binary includes this
//! module (`mod support;`), so it is compiled into every one of them.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

/// The unhashed layer cdylib cargo builds alongside this crate's tests.
///
/// Searched for upward from the test executable, in each ancestor and its
/// `deps/`: stable cargo puts test binaries in `target/<profile>/deps/`,
/// next to the freshest copy of the cdylib (the hardlink one level up is not
/// always refreshed for test builds, so `deps/` wins), while newer cargo
/// puts them in `build/<package>/<hash>/` and the cdylib only in
/// `target/[<triple>/]<profile>/`, several levels up.
pub fn layer_dylib_path() -> PathBuf {
    let exe = std::env::current_exe().expect("test executable path");
    let name = if cfg!(windows) {
        "ferridian_vk_layer.dll"
    } else if cfg!(target_os = "macos") {
        "libferridian_vk_layer.dylib"
    } else {
        "libferridian_vk_layer.so"
    };
    exe.ancestors()
        .skip(1)
        .flat_map(|dir| [dir.join(name), dir.join("deps").join(name)])
        .find(|path| path.is_file())
        .unwrap_or_else(|| {
            panic!(
                "layer cdylib {name} not found in any directory above {} — did the lib target build?",
                exe.display()
            )
        })
}

/// Held for the whole of every test in a binary that sets the process
/// environment (`VK_LAYER_PATH`, the pack) or shares its staging
/// directories, so those tests run one at a time.
///
/// `cargo test` (CI, the docker harness) runs a binary's tests as threads of
/// one process, sixteen at once on a 16-core machine: a `set_var` racing the
/// Vulkan loader's `getenv` is undefined behaviour, and one test's cleanup
/// would delete the manifest and pack its sibling is still loading.
#[allow(dead_code)] // not every test binary has more than one such test
pub fn env_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    // A failing test poisons the lock. What it guards is overwritten
    // wholesale by the next test before anything reads it, so recovering is
    // correct, and it keeps one real failure from cascading into misleading
    // lock-poisoning errors in every test after it.
    match LOCK.get_or_init(Mutex::default).lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}
