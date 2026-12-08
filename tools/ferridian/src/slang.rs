//! Installing the pinned slangc: the official release archive for this host,
//! downloaded from GitHub and checked against the SHA-256 the checkout pins
//! (`ci/slang.sha256`, next to `SLANG_VERSION` in `ci/mesa.Dockerfile`).

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, bail};

use crate::project::Repo;

/// slangc's file name on this host.
pub fn slangc_file() -> String {
    format!("slangc{}", std::env::consts::EXE_SUFFIX)
}

/// The release archive for `version` on this host, if Slang ships one.
pub fn asset_name(version: &str) -> Option<String> {
    asset_for(version, std::env::consts::OS, std::env::consts::ARCH)
}

fn asset_for(version: &str, os: &str, arch: &str) -> Option<String> {
    let os = match os {
        "linux" => "linux",
        "macos" => "macos",
        "windows" => "windows",
        _ => return None,
    };
    let arch = match arch {
        "x86_64" => "x86_64",
        "aarch64" => "aarch64",
        _ => return None,
    };
    Some(format!("slang-{version}-{os}-{arch}.tar.gz"))
}

/// The pinned SHA-256 of `asset` from `sha256sum`-format `text`.
fn pinned_sha256(text: &str, asset: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.starts_with('#'))
        .find_map(|line| {
            let (hash, name) = line.split_once(char::is_whitespace)?;
            (name.trim().trim_start_matches('*') == asset).then(|| hash.to_ascii_lowercase())
        })
}

/// Download, verify and unpack the pinned Slang release into `dest`
/// (which ends up holding `bin/slangc` and the libraries next to it).
pub fn download(repo: &Repo, version: &str, dest: &Path) -> anyhow::Result<PathBuf> {
    let asset = asset_name(version).with_context(|| {
        format!(
            "Slang publishes no release archive for {}-{}",
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    })?;
    let sums = repo.root.join("ci/slang.sha256");
    let text = fs::read_to_string(&sums).with_context(|| format!("reading {}", sums.display()))?;
    let expected = pinned_sha256(&text, &asset).with_context(|| {
        format!(
            "{} pins no SHA-256 for {asset} (was SLANG_VERSION bumped without it?)",
            sums.display()
        )
    })?;
    let url = format!("https://github.com/shader-slang/slang/releases/download/v{version}/{asset}");

    let parent = dest.parent().context("install directory has no parent")?;
    fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    let pid = std::process::id();
    let archive = parent.join(format!(".{asset}.{pid}.part"));
    let staging = parent.join(format!(".slang-{version}.{pid}.tmp"));
    let result = fetch(&url, &archive, &expected)
        .and_then(|()| unpack(&archive, &staging))
        .and_then(|()| {
            let slangc = staging.join("bin").join(slangc_file());
            check_runs(&slangc, version)?;
            if dest.exists() {
                fs::remove_dir_all(dest)
                    .with_context(|| format!("removing the old {}", dest.display()))?;
            }
            fs::rename(&staging, dest)
                .with_context(|| format!("moving it into {}", dest.display()))?;
            Ok(dest.join("bin").join(slangc_file()))
        });
    let _ = fs::remove_file(&archive);
    let _ = fs::remove_dir_all(&staging);
    result
}

fn fetch(url: &str, to: &Path, expected: &str) -> anyhow::Result<()> {
    println!("     downloading {url}");
    let agent = ureq::AgentBuilder::new().try_proxy_from_env(true).build();
    let response = agent
        .get(url)
        .call()
        .with_context(|| format!("downloading {url}"))?;
    let total: Option<u64> = response
        .header("Content-Length")
        .and_then(|l| l.parse().ok());
    let mut reader = response.into_reader();
    let mut file = fs::File::create(to).with_context(|| format!("creating {}", to.display()))?;
    let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = vec![0u8; 1 << 16];
    let mut done: u64 = 0;
    let mut shown = 0;
    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("downloading {url}"))?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
        file.write_all(&buf[..n])?;
        done += n as u64;
        if let Some(total) = total.filter(|t| *t > 0) {
            let tenth = done * 10 / total;
            if tenth > shown {
                if shown == 0 {
                    print!("    ");
                }
                shown = tenth;
                print!(" {}%", tenth * 10);
                let _ = std::io::stdout().flush();
            }
        }
    }
    if shown > 0 {
        println!();
    }
    file.sync_all()?;
    let actual: String = hash
        .finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if actual != expected {
        bail!(
            "{url} has SHA-256 {actual}, but ci/slang.sha256 pins {expected}; \
             not installing it"
        );
    }
    println!("     {} MB, SHA-256 verified", done / 1_000_000);
    Ok(())
}

/// The archives keep `bin/slangc` next to the libraries it loads (`lib/` on
/// Linux and macOS through its rpath, `bin/` on Windows), so unpack the
/// whole tree. `tar` is on every host Slang ships for (Windows 10+ too).
fn unpack(archive: &Path, into: &Path) -> anyhow::Result<()> {
    let _ = fs::remove_dir_all(into);
    fs::create_dir_all(into)?;
    let status = Command::new("tar")
        .arg("-xzf")
        .arg(archive)
        .arg("-C")
        .arg(into)
        .stdin(Stdio::null())
        .status()
        .context("running tar to unpack the Slang archive")?;
    anyhow::ensure!(
        status.success(),
        "tar couldn't unpack {}",
        archive.display()
    );
    Ok(())
}

fn check_runs(slangc: &Path, version: &str) -> anyhow::Result<()> {
    let output = Command::new(slangc)
        .arg("-v")
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("running {}", slangc.display()))?;
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    anyhow::ensure!(
        output.status.success() && text.contains(version),
        "the downloaded slangc doesn't run here (`slangc -v`: {})",
        text.trim()
    );
    println!("     slangc {}", text.trim());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asset_names() {
        assert_eq!(
            asset_for("2026.13", "linux", "x86_64").as_deref(),
            Some("slang-2026.13-linux-x86_64.tar.gz")
        );
        assert_eq!(
            asset_for("2026.13", "macos", "aarch64").as_deref(),
            Some("slang-2026.13-macos-aarch64.tar.gz")
        );
        assert_eq!(asset_for("2026.13", "freebsd", "x86_64"), None);
    }

    #[test]
    fn pinned_hashes() {
        let text =
            "# comment\nABCD  slang-1-linux-x86_64.tar.gz\nef01 *slang-1-macos-aarch64.tar.gz\n";
        assert_eq!(
            pinned_sha256(text, "slang-1-linux-x86_64.tar.gz").as_deref(),
            Some("abcd")
        );
        assert_eq!(
            pinned_sha256(text, "slang-1-macos-aarch64.tar.gz").as_deref(),
            Some("ef01")
        );
        assert_eq!(pinned_sha256(text, "slang-2-linux-x86_64.tar.gz"), None);
    }

    /// The checkout pins a hash for every host Slang ships for, at the
    /// version the container image installs.
    #[test]
    fn checkout_pins_every_host() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let repo = Repo { root };
        let version = repo.slang_version().expect("SLANG_VERSION is pinned");
        let text = fs::read_to_string(repo.root.join("ci/slang.sha256")).unwrap();
        for os in ["linux", "macos", "windows"] {
            for arch in ["x86_64", "aarch64"] {
                let asset = asset_for(&version, os, arch).unwrap();
                let hash = pinned_sha256(&text, &asset)
                    .unwrap_or_else(|| panic!("ci/slang.sha256 has no {asset}"));
                assert_eq!(hash.len(), 64, "{asset}");
            }
        }
    }
}
