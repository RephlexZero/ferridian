//! `ferridian diff`: compare two sets of screenshots the way an eye would,
//! and write an HTML report with a swipe view and a heatmap per shot.
//!
//! The metric is CIE76 colour difference (ΔE in CIELAB) after a 3x3 box
//! blur of both images: the blur keeps dither and temporal-AA jitter from
//! reading as change, and ΔE ≈ 2.3 is about one just-noticeable difference.
//! Each shot reports its mean ΔE, its 99th percentile, and the share of
//! pixels over 2.3 ("visible") and over 10 ("obvious").

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, bail};

use crate::capture;
use crate::project::{Pack, Repo};

#[derive(clap::Args, Debug, Clone)]
pub struct DiffArgs {
    /// Before: a capture directory, `golden`, `latest`, a capture label, or
    /// `rev:<git-rev>` (captured on demand).
    pub before: String,
    /// After (default: `latest`).
    #[arg(default_value = "latest")]
    pub after: String,
    /// Report directory (default: <pack>/.ferridian/diffs/<before>-vs-<after>).
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Fail (exit 1) when any shot has more than this percentage of visibly
    /// changed pixels.
    #[arg(long)]
    pub fail_over: Option<f64>,
    /// Shots for `rev:` captures (default: shots.toml).
    #[arg(long, value_delimiter = ',')]
    pub shots: Vec<String>,
    #[arg(long)]
    pub no_layer: bool,
}

/// One image, 8-bit RGB.
#[derive(Debug, Clone)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

pub fn load_png(path: &Path) -> anyhow::Result<Image> {
    let decoder = png::Decoder::new(std::io::BufReader::new(
        fs::File::open(path).with_context(|| format!("opening {}", path.display()))?,
    ));
    let mut reader = decoder
        .read_info()
        .with_context(|| format!("reading {}", path.display()))?;
    let mut buf = vec![
        0;
        reader
            .output_buffer_size()
            .ok_or(png::DecodingError::LimitsExceeded)?
    ];
    let info = reader.next_frame(&mut buf)?;
    if info.bit_depth != png::BitDepth::Eight {
        bail!("{}: only 8-bit PNGs are supported", path.display());
    }
    let channels = match info.color_type {
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Indexed => bail!("{}: indexed PNGs are not supported", path.display()),
    };
    let mut rgb = Vec::with_capacity((info.width * info.height * 3) as usize);
    for px in buf[..info.buffer_size()].chunks_exact(channels) {
        match channels {
            1 | 2 => rgb.extend_from_slice(&[px[0], px[0], px[0]]),
            _ => rgb.extend_from_slice(&px[..3]),
        }
    }
    Ok(Image {
        width: info.width,
        height: info.height,
        rgb,
    })
}

pub fn save_png(path: &Path, image: &Image) -> anyhow::Result<()> {
    let file = fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), image.width, image.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(&image.rgb)?;
    Ok(())
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// sRGB (0..255) to CIELAB, D65.
fn lab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let (r, g, b) = (
        srgb_to_linear(r / 255.0),
        srgb_to_linear(g / 255.0),
        srgb_to_linear(b / 255.0),
    );
    let x = (0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b) / 0.950_47;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175 * b;
    let z = (0.019_333_9 * r + 0.119_192 * g + 0.950_304_1 * b) / 1.088_83;
    let f = |t: f32| {
        if t > 0.008_856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// 3x3 box blur, then Lab, per pixel.
fn blurred_lab(image: &Image) -> Vec<[f32; 3]> {
    let (w, h) = (image.width as i64, image.height as i64);
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0.0f32; 3];
            let mut n = 0.0;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (sx, sy) = (x + dx, y + dy);
                    if sx < 0 || sy < 0 || sx >= w || sy >= h {
                        continue;
                    }
                    let i = ((sy * w + sx) * 3) as usize;
                    for (s, &v) in sum.iter_mut().zip(&image.rgb[i..i + 3]) {
                        *s += v as f32;
                    }
                    n += 1.0;
                }
            }
            out.push(lab(sum[0] / n, sum[1] / n, sum[2] / n));
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    pub mean: f64,
    pub p99: f64,
    pub max: f64,
    /// Percent of pixels with ΔE > 2.3.
    pub visible: f64,
    /// Percent of pixels with ΔE > 10.
    pub obvious: f64,
}

/// Per-pixel ΔE between two same-sized images, its stats, and a heatmap
/// (the "after" image dimmed to grey, change painted over it).
pub fn compare(before: &Image, after: &Image) -> anyhow::Result<(Stats, Image)> {
    if (before.width, before.height) != (after.width, after.height) {
        bail!(
            "sizes differ: {}x{} vs {}x{}",
            before.width,
            before.height,
            after.width,
            after.height
        );
    }
    let (a, b) = (blurred_lab(before), blurred_lab(after));
    let delta: Vec<f32> = a
        .iter()
        .zip(&b)
        .map(|(p, q)| {
            ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
        })
        .collect();
    let n = delta.len().max(1) as f64;
    let mut sorted = delta.clone();
    sorted.sort_by(|x, y| x.total_cmp(y));
    let stats = Stats {
        mean: delta.iter().map(|&d| d as f64).sum::<f64>() / n,
        p99: sorted
            .get(((sorted.len() as f64) * 0.99) as usize)
            .copied()
            .unwrap_or(0.0) as f64,
        max: sorted.last().copied().unwrap_or(0.0) as f64,
        visible: delta.iter().filter(|&&d| d > 2.3).count() as f64 * 100.0 / n,
        obvious: delta.iter().filter(|&&d| d > 10.0).count() as f64 * 100.0 / n,
    };
    let mut heat = Vec::with_capacity(after.rgb.len());
    for (i, &d) in delta.iter().enumerate() {
        let px = &after.rgb[i * 3..i * 3 + 3];
        let grey = (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) * 0.35;
        // Below one JND: just the dimmed image. Then yellow at 2.3 to red at 10+.
        let (color, alpha) = if d <= 2.3 {
            ([grey, grey, grey], 0.0)
        } else {
            let t = ((d - 2.3) / 7.7).clamp(0.0, 1.0);
            ([255.0, 230.0 * (1.0 - t) + 30.0 * t, 40.0], 0.55 + 0.45 * t)
        };
        for channel in color {
            heat.push(
                (grey * (1.0 - alpha) + channel * alpha)
                    .round()
                    .clamp(0.0, 255.0) as u8,
            );
        }
    }
    Ok((
        stats,
        Image {
            width: after.width,
            height: after.height,
            rgb: heat,
        },
    ))
}

/// Resolve a side of the comparison to a directory of PNGs.
fn resolve(
    pack: &Pack,
    repo: Option<&Repo>,
    which: &str,
    args: &DiffArgs,
) -> anyhow::Result<PathBuf> {
    if which == "golden" || which == "goldens" {
        return Ok(pack.root.join("goldens"));
    }
    if let Some(rev) = which.strip_prefix("rev:") {
        let repo = repo.context("capturing a revision needs a Ferridian checkout")?;
        let snapshot = capture::snapshot_at(pack, rev)?;
        let out = capture::captures_dir(pack).join(format!(
            "rev-{}",
            snapshot
                .root
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
        ));
        let shots = capture::select(pack, &args.shots)?;
        let complete = shots
            .iter()
            .all(|s| out.join(format!("{}.png", s.name)).is_file());
        if !complete {
            capture::capture(&snapshot, repo, &shots, &out, !args.no_layer, 420, None)?;
        } else {
            println!("using cached capture of {rev}: {}", out.display());
        }
        return Ok(out);
    }
    let path = PathBuf::from(which);
    if path.is_dir() {
        return Ok(path);
    }
    let label = capture::captures_dir(pack).join(which);
    if label.is_dir() {
        return Ok(fs::canonicalize(&label).unwrap_or(label));
    }
    bail!("{which:?} is not a capture directory, `golden`, `latest`, a capture label or rev:<rev>")
}

pub fn run(pack: &Pack, repo: Option<&Repo>, args: DiffArgs) -> anyhow::Result<ExitCode> {
    let before = resolve(pack, repo, &args.before, &args)?;
    let after = resolve(pack, repo, &args.after, &args)?;
    let slug = |s: &str| {
        s.chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect::<String>()
    };
    let out = args.out.clone().unwrap_or_else(|| {
        pack.state_dir().join("diffs").join(format!(
            "{}-vs-{}",
            slug(&args.before),
            slug(&args.after)
        ))
    });
    let report = report(&before, &after, &out)?;
    println!(
        "{:<20} {:>8} {:>8} {:>9} {:>9}",
        "shot", "mean ΔE", "p99 ΔE", "visible%", "obvious%"
    );
    let mut worst: f64 = 0.0;
    for (name, stats) in &report.rows {
        match stats {
            Ok(s) => {
                worst = worst.max(s.visible);
                println!(
                    "{name:<20} {:>8.2} {:>8.2} {:>9.2} {:>9.2}",
                    s.mean, s.p99, s.visible, s.obvious
                );
            }
            Err(e) => println!("{name:<20} {e}"),
        }
    }
    for missing in &report.unmatched {
        println!("{missing:<20} only in one side");
    }
    println!("report: {}", out.join("index.html").display());
    if let Some(limit) = args.fail_over
        && worst > limit
    {
        eprintln!("{worst:.2}% of pixels visibly changed in the worst shot (limit {limit}%)");
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
}

pub struct Report {
    pub rows: Vec<(String, Result<Stats, String>)>,
    pub unmatched: Vec<String>,
}

fn pngs(dir: &Path) -> anyhow::Result<Vec<String>> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.strip_suffix(".png").map(str::to_owned)
        })
        .collect();
    names.sort();
    Ok(names)
}

/// Compare every shot present on both sides and write `out/index.html`.
pub fn report(before: &Path, after: &Path, out: &Path) -> anyhow::Result<Report> {
    fs::create_dir_all(out)?;
    let (a, b) = (pngs(before)?, pngs(after)?);
    let common: Vec<&String> = a.iter().filter(|n| b.contains(n)).collect();
    let unmatched: Vec<String> = a
        .iter()
        .filter(|n| !b.contains(n))
        .chain(b.iter().filter(|n| !a.contains(n)))
        .cloned()
        .collect();
    let mut rows = Vec::new();
    let mut html = String::from(HTML_HEAD);
    let _ = writeln!(
        html,
        "<header><h1>Ferridian capture diff</h1><p><b>before</b> {}<br><b>after</b> {}</p>\
         <p class=dim>ΔE76 in CIELAB after a 3×3 blur; 2.3 ≈ one just-noticeable difference. \
         Drag across an image to swipe between before and after.</p></header>",
        html_escape(&before.display().to_string()),
        html_escape(&after.display().to_string())
    );
    for name in common {
        let loaded = load_png(&before.join(format!("{name}.png")))
            .and_then(|x| Ok((x, load_png(&after.join(format!("{name}.png")))?)));
        let result = loaded.and_then(|(x, y)| compare(&x, &y));
        match result {
            Ok((stats, heat)) => {
                fs::copy(
                    before.join(format!("{name}.png")),
                    out.join(format!("{name}.before.png")),
                )?;
                fs::copy(
                    after.join(format!("{name}.png")),
                    out.join(format!("{name}.after.png")),
                )?;
                save_png(&out.join(format!("{name}.heat.png")), &heat)?;
                let verdict = if stats.visible < 0.5 {
                    "same"
                } else if stats.obvious < 2.0 {
                    "subtle"
                } else {
                    "changed"
                };
                let _ = writeln!(
                    html,
                    r#"<section><h2>{name} <span class="tag {verdict}">{verdict}</span></h2>
<p class=stats>mean ΔE {:.2} · p99 {:.2} · max {:.1} · visible {:.2}% · obvious {:.2}%</p>
<div class=row>
 <figure class=swipe><img src="{name}.before.png"><img class=top src="{name}.after.png"><figcaption>before ◂ swipe ▸ after</figcaption></figure>
 <figure><img src="{name}.heat.png"><figcaption>heatmap (yellow ≥ 2.3, red ≥ 10)</figcaption></figure>
</div></section>"#,
                    stats.mean, stats.p99, stats.max, stats.visible, stats.obvious
                );
                rows.push((name.clone(), Ok(stats)));
            }
            Err(e) => {
                let _ = writeln!(
                    html,
                    "<section><h2>{name}</h2><p>{}</p></section>",
                    html_escape(&format!("{e:#}"))
                );
                rows.push((name.clone(), Err(format!("{e:#}"))));
            }
        }
    }
    if !unmatched.is_empty() {
        let _ = writeln!(
            html,
            "<section><h2>Only on one side</h2><p>{}</p></section>",
            html_escape(&unmatched.join(", "))
        );
    }
    html.push_str(HTML_TAIL);
    fs::write(out.join("index.html"), html)?;
    Ok(Report { rows, unmatched })
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

const HTML_HEAD: &str = r#"<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Capture diff</title><style>
:root{--bg:#f6f6f4;--fg:#1b1b1b;--dim:#666;--card:#fff;--line:#ddd}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--fg:#e8e8e8;--dim:#999;--card:#1d1d1d;--line:#333}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0;padding:16px}
header,section{max-width:1600px;margin:0 auto 24px}
section{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px}
h1{font-size:22px}h2{font-size:17px;margin:4px 0}.dim,.stats{color:var(--dim)}
.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}
figure{margin:0}figure img{width:100%;display:block;border-radius:4px}
figcaption{color:var(--dim);font-size:13px;margin-top:4px}
.swipe{position:relative;cursor:ew-resize}.swipe .top{position:absolute;inset:0;clip-path:inset(0 0 0 50%)}
.tag{font-size:12px;padding:2px 8px;border-radius:10px;vertical-align:middle}
.same{background:#2e7d3233;color:#2e7d32}.subtle{background:#f9a82533;color:#b8860b}.changed{background:#c6282833;color:#c62828}
</style></head><body>
"#;

const HTML_TAIL: &str = r#"<script>
for (const f of document.querySelectorAll('.swipe')) {
  const top = f.querySelector('.top');
  const move = e => { const r = f.getBoundingClientRect(); const x = ((e.touches ? e.touches[0].clientX : e.clientX) - r.left) / r.width; top.style.clipPath = `inset(0 0 0 ${Math.max(0, Math.min(1, x)) * 100}%)`; };
  f.addEventListener('mousemove', move); f.addEventListener('touchmove', move, {passive: true});
}
</script></body></html>
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(w: u32, h: u32, rgb: [u8; 3]) -> Image {
        Image {
            width: w,
            height: h,
            rgb: (0..w * h).flat_map(|_| rgb).collect(),
        }
    }

    #[test]
    fn identical_images_have_no_difference() {
        let a = flat(8, 8, [120, 80, 40]);
        let (stats, _) = compare(&a, &a.clone()).unwrap();
        assert_eq!(stats.mean, 0.0);
        assert_eq!(stats.visible, 0.0);
    }

    #[test]
    fn a_one_level_change_is_invisible_and_a_big_one_is_obvious() {
        let a = flat(8, 8, [120, 120, 120]);
        let (small, _) = compare(&a, &flat(8, 8, [121, 120, 120])).unwrap();
        assert!(small.visible == 0.0, "{small:?}");
        let (big, heat) = compare(&a, &flat(8, 8, [200, 60, 60])).unwrap();
        assert!(big.obvious > 99.0, "{big:?}");
        // Painted red-ish in the heatmap.
        assert!(heat.rgb[0] > 200 && heat.rgb[2] < 80);
    }

    #[test]
    fn single_pixel_noise_is_blurred_down() {
        let a = flat(16, 16, [100, 100, 100]);
        let mut b = a.clone();
        let i = (8 * 16 + 8) * 3;
        b.rgb[i..i + 3].copy_from_slice(&[112, 112, 112]);
        let (stats, _) = compare(&a, &b).unwrap();
        assert_eq!(stats.visible, 0.0, "{stats:?}");
    }

    #[test]
    fn png_round_trip_and_report() {
        let dir = std::env::temp_dir().join(format!("ferridian-diff-{}", std::process::id()));
        let (a, b, out) = (dir.join("a"), dir.join("b"), dir.join("out"));
        fs::create_dir_all(&a).unwrap();
        fs::create_dir_all(&b).unwrap();
        save_png(&a.join("noon.png"), &flat(8, 8, [10, 20, 30])).unwrap();
        save_png(&b.join("noon.png"), &flat(8, 8, [200, 20, 30])).unwrap();
        save_png(&b.join("night.png"), &flat(8, 8, [0, 0, 0])).unwrap();
        let report = report(&a, &b, &out).unwrap();
        assert_eq!(report.rows.len(), 1);
        assert_eq!(report.unmatched, vec!["night".to_owned()]);
        assert!(out.join("noon.heat.png").is_file());
        let html = fs::read_to_string(out.join("index.html")).unwrap();
        assert!(html.contains("changed"));
        fs::remove_dir_all(&dir).unwrap();
    }
}
