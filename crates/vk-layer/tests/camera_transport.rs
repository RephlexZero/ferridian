//! Proves the shim → layer camera transport end to end: a real JVM, loading
//! the real cdylib, calling the real generated `NativeBridge.java` — no seam
//! mocked. The JVM and this test are separate OS processes, so the only way
//! to observe what the JVM privately wrote into `camera_transport`'s process
//! state is to have the JVM read it back itself (through the same generated
//! getters a real shim would use) and print it; this test spawns `java`
//! against a tiny throwaway harness class and parses stdout.
//!
//! Doesn't need a GPU: `System.load` only resolves the cdylib's own direct
//! link dependencies, and none of the exported symbols here touch Vulkan
//! (ash dlopens `libvulkan.so.1` lazily, from inside actual layer-negotiation
//! calls this test never makes) — so this runs everywhere, GPU or not.

use std::path::PathBuf;
use std::process::Command;

use ferridian_contract::CameraUniforms;

mod support;
use support::layer_dylib_path;

/// snake_case -> camelCase, matching `tools/shim-codegen`'s own
/// `java_field_name` exactly (duplicated rather than shared: nextest test
/// binaries don't share modules, and `tools/shim-codegen`'s own
/// `generated_java_is_stable` insta test is what actually guards the two
/// from drifting apart).
fn java_field_name(snake: &str) -> String {
    let mut out = String::with_capacity(snake.len());
    let mut upper_next = false;
    for c in snake.chars() {
        if c == '_' {
            upper_next = true;
        } else if upper_next {
            out.extend(c.to_uppercase());
            upper_next = false;
        } else {
            out.push(c);
        }
    }
    out
}

fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

fn generated_native_bridge_source() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../shim/core/src/main/generated/io/ferridian/shim/contract/NativeBridge.java")
}

#[test]
fn native_bridge_round_trips_through_a_real_jvm() {
    let dylib = layer_dylib_path();
    let workdir =
        std::env::temp_dir().join(format!("ferridian-camera-transport-{}", std::process::id()));
    let package_dir = workdir.join("io/ferridian/shim/contract");
    std::fs::create_dir_all(&package_dir).expect("create package dir");
    std::fs::copy(
        generated_native_bridge_source(),
        package_dir.join("NativeBridge.java"),
    )
    .expect("stage the real generated NativeBridge.java");

    // One distinct, non-integer value per field of CameraUniforms::STD140_FIELDS
    // (all 79 of them, in table order — the same order publishCamera's
    // parameter list and this file's own getter calls must both honour). No
    // two values coincide and none is a simple multiple of another, so a
    // getter wired to the wrong native field, a JNI parameter off by a slot,
    // or (crucially, now that whole matrices are in this table) a
    // transposed matrix all show up as a readback that does not match what
    // was published, rather than accidentally reproducing it. See
    // `crates/contract`'s `CameraUniforms::STD140_FIELDS` for what each name
    // means; this test only proves the transport carries them through the
    // real JNI ABI unchanged, not any geometric property of the matrices.
    let values: Vec<f32> = (0..CameraUniforms::STD140_FIELDS.len())
        .map(|i| 0.101 + i as f32 * 0.751)
        .collect();

    let getter_names: Vec<String> = CameraUniforms::STD140_FIELDS
        .iter()
        .map(|(name, _offset)| format!("current{}", capitalize(&java_field_name(name))))
        .collect();

    let dylib_path = dylib
        .to_str()
        .expect("dylib path is valid UTF-8")
        .replace("\\", "/");
    let publish_args = values
        .iter()
        .map(|v| format!("{v:?}f"))
        .collect::<Vec<_>>()
        .join(", ");
    let println_calls = getter_names
        .iter()
        .map(|name| format!("        System.out.println(NativeBridge.{name}());"))
        .collect::<Vec<_>>()
        .join("\n");
    let harness = format!(
        r#"
import io.ferridian.shim.contract.NativeBridge;

public final class CameraTransportProbe {{
    public static void main(String[] args) {{
        System.load("{dylib_path}");
        NativeBridge.publishCamera({publish_args});
{println_calls}
    }}
}}
"#
    );
    std::fs::write(workdir.join("CameraTransportProbe.java"), harness).expect("write harness");

    let javac = Command::new("javac")
        .arg("-d")
        .arg(&workdir)
        .arg(package_dir.join("NativeBridge.java"))
        .arg(workdir.join("CameraTransportProbe.java"))
        .output()
        .expect("javac runs");
    assert!(
        javac.status.success(),
        "javac failed to compile the generated NativeBridge + probe harness:\n{}",
        String::from_utf8_lossy(&javac.stderr)
    );

    let run = Command::new("java")
        .arg("-cp")
        .arg(&workdir)
        .arg("CameraTransportProbe")
        .output()
        .expect("java runs");
    assert!(
        run.status.success(),
        "java exited non-zero:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );

    let readback: Vec<f32> = String::from_utf8(run.stdout)
        .expect("stdout is UTF-8")
        .lines()
        .map(|line| {
            line.trim()
                .parse()
                .unwrap_or_else(|_| panic!("{line:?} parses as f32"))
        })
        .collect();
    assert_eq!(
        readback,
        values,
        "the JVM must read back exactly what it published, through the real JNI ABI, for \
         every one of CameraUniforms::STD140_FIELDS's {} entries — a getter wired to the wrong \
         native field, a JNI parameter off by a slot, or a transposed matrix all change some \
         number here rather than coincidentally reproducing it",
        values.len()
    );

    std::fs::remove_dir_all(&workdir).ok();
}

/// The in-game menus' control natives through the same real JVM: strings
/// cross JNI both ways (a non-ASCII path in through `selectPack`, back out
/// through `packMessage`), the state machine reads back, and the constant
/// setters link and run. Hand-written JNI function-table access is exactly
/// the code that only a real JVM can check.
#[test]
fn pack_control_natives_round_trip_through_a_real_jvm() {
    let dylib = layer_dylib_path();
    let workdir =
        std::env::temp_dir().join(format!("ferridian-pack-control-{}", std::process::id()));
    let package_dir = workdir.join("io/ferridian/shim/contract");
    std::fs::create_dir_all(&package_dir).expect("create package dir");
    std::fs::copy(
        generated_native_bridge_source(),
        package_dir.join("NativeBridge.java"),
    )
    .expect("stage the real generated NativeBridge.java");
    let dylib_path = dylib
        .to_str()
        .expect("dylib path is valid UTF-8")
        .replace("\\", "/");
    let harness = format!(
        r#"
import io.ferridian.shim.contract.NativeBridge;

public final class PackControlProbe {{
    public static void main(String[] args) {{
        System.load("{dylib_path}");
        System.out.println(NativeBridge.packState());
        System.out.println("[" + NativeBridge.packMessage() + "]");
        NativeBridge.selectPack("/tmp/shäder päcks/férrous/build");
        System.out.println(NativeBridge.packState());
        System.out.println("[" + NativeBridge.packMessage() + "]");
        NativeBridge.setConstant("bloom_intensity", 1.25f, 0f, 0f, 0f);
        NativeBridge.clearConstants();
        NativeBridge.selectPack("");
        System.out.println(NativeBridge.packState());
        System.out.println("[" + NativeBridge.packMessage() + "]");
        NativeBridge.selectPack(null);
        System.out.println(NativeBridge.PACK_PENDING);
    }}
}}
"#
    );
    std::fs::write(workdir.join("PackControlProbe.java"), harness).expect("write harness");
    let javac = Command::new("javac")
        .arg("-encoding")
        .arg("UTF-8")
        .arg("-d")
        .arg(&workdir)
        .arg(package_dir.join("NativeBridge.java"))
        .arg(workdir.join("PackControlProbe.java"))
        .output()
        .expect("javac runs");
    assert!(
        javac.status.success(),
        "javac failed:\n{}",
        String::from_utf8_lossy(&javac.stderr)
    );
    let run = Command::new("java")
        .arg("-Dstdout.encoding=UTF-8")
        // JDKs before 19 ignore stdout.encoding; this is the older spelling.
        .arg("-Dsun.stdout.encoding=UTF-8")
        .arg("-cp")
        .arg(&workdir)
        .arg("PackControlProbe")
        .output()
        .expect("java runs");
    assert!(
        run.status.success(),
        "java exited non-zero:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8(run.stdout).expect("stdout is UTF-8");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        [
            "0",
            "[]",
            "2",
            "[/tmp/shäder päcks/férrous/build]",
            "2",
            "[]",
            "2",
        ],
        "idle, then a queued pack whose path survived JNI both ways, then a queued 'off'"
    );
    std::fs::remove_dir_all(&workdir).ok();
}
