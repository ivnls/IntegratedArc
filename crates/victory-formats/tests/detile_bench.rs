//! Detile/tile timing through the public API only, so the same file builds
//! against `main` and against #1716. Each case is timed `REPEATS` times and
//! reported as median (p10-p90) per pass; a pass is `iters` copies of every
//! selected mip.
//!
//! cargo test --release -p victory-formats --test detile_bench -- --ignored --nocapture

use std::hint::black_box;
use std::time::Instant;

use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

const REPEATS: usize = 15;

fn desc([width, height]: [u32; 2], mips: u32, element_bytes: u32, block: u32, swizzle: Swizzle) -> Desc {
    Desc { dimension: Dimension::Tex2d, width, height, depth: 1, mips, element_bytes, block, samples: 1, swizzle }
}

fn fill(buf: &mut [u8]) {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for b in buf.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = x as u8;
    }
}

/// Which mips a case copies.
#[derive(Clone, Copy)]
enum Mips {
    First,
    All,
    /// Mips no wider than this many elements: the small end of the chain,
    /// where the mip tail is.
    AtMost(u32),
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

#[test]
#[ignore = "benchmark"]
fn detile_tile_medians() {
    let cases: &[(&str, Desc, Mips, usize)] = &[
        ("4K BC7 64KB_S mip0", desc([4096, 4096], 1, 16, 4, Swizzle::SW_64KB_S), Mips::First, 8),
        ("4K BC1 64KB_S mip0", desc([4096, 4096], 1, 8, 4, Swizzle::SW_64KB_S), Mips::First, 16),
        ("2K RGBA8 64KB_S mip0", desc([2048, 2048], 1, 4, 1, Swizzle::SW_64KB_S), Mips::First, 8),
        ("2K R8 64KB_S mip0", desc([2048, 2048], 1, 1, 1, Swizzle::SW_64KB_S), Mips::First, 16),
        ("2K RGBA8 64KB_D mip0", desc([2048, 2048], 1, 4, 1, Swizzle::SW_64KB_D), Mips::First, 8),
        ("1K BC7 4KB_S mip0", desc([1024, 1024], 1, 16, 4, Swizzle::SW_4KB_S), Mips::First, 64),
        ("4K BC7 64KB_S all 13 mips", desc([4096, 4096], 13, 16, 4, Swizzle::SW_64KB_S), Mips::All, 8),
        ("2K RGBA8 64KB_S all 12 mips", desc([2048, 2048], 12, 4, 1, Swizzle::SW_64KB_S), Mips::All, 8),
        ("4K BC7 64KB_S mips <=64 wide", desc([4096, 4096], 13, 16, 4, Swizzle::SW_64KB_S), Mips::AtMost(64), 2000),
        ("2K RGBA8 64KB_S mips <=128 wide", desc([2048, 2048], 12, 4, 1, Swizzle::SW_64KB_S), Mips::AtMost(128), 2000),
        ("256 RGBA8 64KB_S all 9 mips", desc([256, 256], 9, 4, 1, Swizzle::SW_64KB_S), Mips::All, 2000),
        ("256 BC7 4KB_S all 7 mips", desc([256, 256], 7, 16, 4, Swizzle::SW_4KB_S), Mips::All, 2000),
    ];
    eprintln!("{:<34} {:>28} {:>28}", "case", "detile us/pass med (p10-p90)", "tile us/pass med (p10-p90)");
    for &(label, d, which, iters) in cases {
        let layout = Layout::new(&d).unwrap();
        let mut tiled = vec![0u8; layout.size as usize];
        fill(&mut tiled);
        // One linear buffer per selected mip, 256-byte row pitch.
        let mut mips: Vec<(u32, usize, usize, Vec<u8>)> = Vec::new();
        for (i, m) in layout.mips.iter().enumerate() {
            let keep = match which {
                Mips::First => i == 0,
                Mips::All => true,
                Mips::AtMost(w) => m.width <= w,
            };
            if !keep {
                continue;
            }
            let row_pitch = (m.width as usize * d.element_bytes as usize).next_multiple_of(256);
            let depth_pitch = row_pitch * m.height as usize;
            mips.push((i as u32, row_pitch, depth_pitch, vec![0u8; depth_pitch]));
        }
        assert!(!mips.is_empty(), "{label}: no mips selected");
        let mut times = [[0f64; REPEATS]; 2];
        for r in 0..REPEATS {
            let t = Instant::now();
            for _ in 0..iters {
                for (mip, row_pitch, depth_pitch, linear) in mips.iter_mut() {
                    layout.detile(black_box(&tiled), *mip, 0, black_box(linear), *row_pitch, *depth_pitch).unwrap();
                }
            }
            times[0][r] = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let t = Instant::now();
            for _ in 0..iters {
                for (mip, row_pitch, depth_pitch, linear) in mips.iter() {
                    layout.tile(black_box(&mut tiled), *mip, 0, black_box(linear), *row_pitch, *depth_pitch).unwrap();
                }
            }
            times[1][r] = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        }
        let [d_us, t_us] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            format!("{:9.2} ({:.2}-{:.2})", percentile(&v, 0.5), percentile(&v, 0.1), percentile(&v, 0.9))
        });
        eprintln!("{label:<34} {d_us:>28} {t_us:>28}");
    }
}

#[test]
#[ignore = "benchmark"]
fn detile_per_mip() {
    for (label, d) in [
        ("2K RGBA8 64KB_S", desc([2048, 2048], 12, 4, 1, Swizzle::SW_64KB_S)),
        ("4K BC7 64KB_S", desc([4096, 4096], 13, 16, 4, Swizzle::SW_64KB_S)),
    ] {
        let layout = Layout::new(&d).unwrap();
        let mut tiled = vec![0u8; layout.size as usize];
        fill(&mut tiled);
        for (i, m) in layout.mips.iter().enumerate() {
            if m.width > 256 {
                continue;
            }
            let row_pitch = (m.width as usize * d.element_bytes as usize).next_multiple_of(256);
            let depth_pitch = row_pitch * m.height as usize;
            let mut linear = vec![0u8; depth_pitch];
            let iters = 20_000;
            let mut v = [0f64; REPEATS];
            for r in v.iter_mut() {
                let t = Instant::now();
                for _ in 0..iters {
                    layout.detile(black_box(&tiled), i as u32, 0, black_box(&mut linear), row_pitch, depth_pitch).unwrap();
                }
                *r = t.elapsed().as_secs_f64() * 1e9 / iters as f64;
            }
            v.sort_by(f64::total_cmp);
            eprintln!("{label} mip {i:2} {:4}x{:<4} detile {:8.1} ns", m.width, m.height, percentile(&v, 0.5));
        }
    }
}
