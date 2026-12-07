//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator's
//! source fingerprint (`VICTORY_TRANSLATOR` from `build.rs`, i.e.
//! `victory-shader` sources + `shader_cache.rs` + `Cargo.lock`) and by its
//! translation/host settings, so unrelated rebuilds never invalidate the cache
//! while a translator change or host switch change never serves a stale entry.
//! Entries go through `victory-pipeline`'s content-addressed cache, which
//! writes them atomically; an entry that does not read back is translated again.
//!
//! Translation failures (`VSHF`) are cached under the same fingerprint key so
//! known-untranslatable shaders are not retried on every launch or shard, and
//! are automatically retried whenever the translator or settings change.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Source fingerprint of `victory-shader` + `shader_cache.rs` from `build.rs`.
pub fn translator_fingerprint() -> &'static str {
    env!("VICTORY_TRANSLATOR")
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Parsed `VICTORY_WAVE_WIDE` targeted 16-hex shader hash list (when set to a
/// comma-separated hash list instead of global `"1"` or `"max:<N>"`).
fn parse_wave_wide_hashes(val: Option<&str>) -> Vec<String> {
    let Some(v) = val.map(str::trim).filter(|v| !v.is_empty()) else {
        return Vec::new();
    };
    if v == "0" || v == "1" || v.starts_with("max:") {
        return Vec::new();
    }
    v.split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .collect()
}

fn wave_wide_hashes() -> &'static [String] {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| parse_wave_wide_hashes(std::env::var("VICTORY_WAVE_WIDE").ok().as_deref()))
}

fn wave_wide_targeted(container: &[u8]) -> bool {
    let hashes = wave_wide_hashes();
    if hashes.is_empty() {
        return false;
    }
    let hex = blake3::hash(container).to_hex();
    let short = &hex[..16];
    hashes.iter().any(|h| h == short)
}

/// What identifies this translator build: the BLAKE3 of `victory-shader`'s
/// sources (`VICTORY_TRANSLATOR` from `build.rs`), the active translation
/// discriminators (`loop_limit`, `group_sync`, `helper_own`,
/// `STRIDE_ABI_VERSION`, `shader_opt`), host limits (`heap_views`, wave
/// lanes, barycentrics), and all translation-affecting switches.
fn build() -> [u8; 32] {
    // Probe host device features (wave lanes, barycentrics) and view heap limit
    // before hashing so cached translations match this GPU's exact limits.
    let _ = crate::host::host();
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = env!("VICTORY_TRANSLATOR").as_bytes().to_vec();
        bytes.extend_from_slice(&limit.to_le_bytes());
        for word in victory_shader::emit::translation_discriminators() {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        // Keep every switch that alters translated DXIL in the key.
        // Targeted hash lists in `VICTORY_WAVE_WIDE` are mixed per-shader in
        // `host_shader` so unrelated cached shaders stay valid.
        let global_wide = wave_wide_hashes().is_empty();
        for name in [
            "VICTORY_WAVE_WIDE",
            "VICTORY_WAVE_DEEP_SKIPS",
            "VICTORY_WAVE_OWN_BITS",
            "VICTORY_WAVE_SIZE_MODE",
            "VICTORY_HELPER_OWN",
            "VICTORY_GROUP_SYNC",
            "VICTORY_STRIDE_CBV",
            "VICTORY_SHADER_LOOP_LIMIT",
            "VICTORY_PIXEL_LOOP_BUDGET",
            "VICTORY_F16_NEAREST",
            "VICTORY_HOST_WAVE",
            "VICTORY_PS_HALVES",
            "VICTORY_DENORM",
            "VICTORY_NAN_GUARD",
            "VICTORY_BVH_BUILDER",
            "VICTORY_WAVE_RULES",
            "VICTORY_WIDE_SAFE",
            "VICTORY_WAVE_AGNOSTIC_GROUP",
            "VICTORY_WATER_TILE_APPEND",
            "VICTORY_WATER_ALL_WRITE",
            "VICTORY_WATER_LOCAL_PLAIN",
        ] {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            if (name != "VICTORY_WAVE_WIDE" || global_wide)
                && let Some(value) = std::env::var_os(name)
            {
                bytes.extend_from_slice(value.as_encoded_bytes());
            }
            bytes.push(0);
        }
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    for setting in victory_shader::emit::host_settings() {
        hash.update(&setting.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

fn shader_key_for(
    base: [u8; 32],
    container: &[u8],
    wave_wide: bool,
    water_licm: bool,
) -> [u8; 32] {
    let water_licm = water_licm && victory_shader::emit::is_water_licm_target(container);
    let p4b = victory_shader::emit::phase4b_container_bits(container);
    if !wave_wide && !water_licm && p4b == 0 {
        return base;
    }
    let mut h = blake3::Hasher::new();
    h.update(&base);
    if wave_wide {
        h.update(b"VICTORY_WAVE_WIDE=targeted");
    }
    if water_licm {
        h.update(b"VICTORY_WATER_LICM=targeted");
    }
    if p4b != 0 {
        h.update(b"VICTORY_P4B=");
        h.update(&p4b.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let targeted = wave_wide_targeted(container);
    let translate = |c: &[u8]| {
        victory_shader::emit::with_wave_wide(targeted, || victory_shader::emit::translate(c))
            .map_err(|e| e.to_string())
    };
    let key = shader_key_for(
        build(),
        container,
        targeted,
        victory_shader::emit::water_licm(),
    );
    match CACHE.get() {
        Some(cache) => cached(cache, &key, container, translate),
        None => translate(container),
    }
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let container = input.get(32..).ok_or_else(|| {
            anyhow::anyhow!("shader cache key shorter than 32-byte build prefix")
        })?;
        match (self.translate)(container) {
            Ok(shader) => Ok(encode(&shader)),
            Err(err) => Ok(encode_failure(&err)),
        }
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some(entry) = std::fs::read(&path).ok().and_then(|b| decode_entry(&b)) {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, if entry.is_ok() { "translated and cached" } else { "failed and cached" })
            } else {
                (&HITS, if entry.is_ok() { "from the cache" } else { "failure from the cache" })
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return entry;
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH1";
const FAIL_MAGIC: &[u8; 4] = b"VSHF";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    out
}

fn encode_failure(err: &str) -> Vec<u8> {
    let bytes = err.as_bytes();
    let mut out = Vec::with_capacity(8 + bytes.len());
    out.extend_from_slice(FAIL_MAGIC);
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
    out
}

fn decode_failure(bytes: &[u8]) -> Option<String> {
    if bytes.len() < 8 || &bytes[..4] != FAIL_MAGIC {
        return None;
    }
    let len = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
    let payload = bytes.get(8..)?;
    (payload.len() == len)
        .then(|| String::from_utf8(payload.to_vec()).ok())
        .flatten()
}

fn decode_entry(bytes: &[u8]) -> Option<Result<HostShader, String>> {
    if bytes.starts_with(FAIL_MAGIC) {
        return decode_failure(bytes).map(Err);
    }
    decode(bytes).map(Ok)
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are cached per build fingerprint and retried on another build.
        let fail_runs = AtomicU64::new(0);
        let fail = |_: &[u8]| {
            fail_runs.fetch_add(1, Ordering::Relaxed);
            Err::<HostShader, _>("unsupported".to_owned())
        };
        assert_eq!(cached(&cache, &build, b"other", fail), Err("unsupported".to_owned()));
        assert_eq!(cached(&cache, &build, b"other", fail), Err("unsupported".to_owned()));
        assert_eq!(fail_runs.load(Ordering::Relaxed), 1, "cached failure avoids re-translating");
        assert_eq!(cached(&cache, &[8; 32], b"other", fail), Err("unsupported".to_owned()));
        assert_eq!(fail_runs.load(Ordering::Relaxed), 2, "new build retries failed shader");
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);

        let err_bytes = encode_failure("bad op");
        assert_eq!(decode_entry(&err_bytes), Some(Err("bad op".to_owned())));
        assert_eq!(decode_entry(&err_bytes[..err_bytes.len() - 1]), None);
        assert_eq!(decode_entry(&[err_bytes.as_slice(), &[0]].concat()), None);
    }

    #[test]
    fn shader_opt_mask_distinguishes_default_and_wide_cache_keys() {
        let key_for = |disc: [u32; 3], settings: [u32; 4]| {
            let mut bytes = env!("VICTORY_TRANSLATOR").as_bytes().to_vec();
            for s in settings {
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            for w in disc {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            *blake3::hash(&bytes).as_bytes()
        };
        let pack = victory_shader::emit::pack_translation_discriminators;
        let base_s = [1_000_000, 32, 32, 8 << 1];
        let base_d = pack(victory_shader::emit::DEFAULT_LOOP_LIMIT, 1, true, 2, 63);
        let k_base = key_for(base_d, base_s);
        let k127 = key_for(pack(victory_shader::emit::DEFAULT_LOOP_LIMIT, 1, true, 2, 127), base_s);
        let k_force32 = key_for(base_d, [1_000_000, 32, 32, (8 << 1) | (1 << 9)]);
        let k_no_helper = key_for(pack(victory_shader::emit::DEFAULT_LOOP_LIMIT, 1, false, 2, 63), base_s);
        let k_sync2 = key_for(pack(victory_shader::emit::DEFAULT_LOOP_LIMIT, 2, true, 2, 63), base_s);
        let k_loop1024 = key_for(pack(1024, 1, true, 2, 63), base_s);
        let k_abi1 = key_for(pack(victory_shader::emit::DEFAULT_LOOP_LIMIT, 1, true, 1, 63), base_s);
        assert_ne!(k_base, k127, "opt::WIDE (127) must produce a distinct shader cache key");
        assert_ne!(k_base, k_force32, "WaveSizeMode must produce a distinct shader cache key");
        assert_ne!(k_base, k_no_helper, "helper_own must produce a distinct shader cache key");
        assert_ne!(k_base, k_sync2, "VICTORY_GROUP_SYNC must produce a distinct shader cache key");
        assert_ne!(k_base, k_loop1024, "VICTORY_SHADER_LOOP_LIMIT must produce a distinct shader cache key");
        assert_ne!(k_base, k_abi1, "STRIDE_ABI_VERSION must produce a distinct shader cache key");
    }

    #[test]
    fn parse_wave_wide_hashes_accepts_only_hash_lists() {
        assert!(parse_wave_wide_hashes(None).is_empty());
        assert!(parse_wave_wide_hashes(Some("0")).is_empty());
        assert!(parse_wave_wide_hashes(Some("1")).is_empty());
        assert!(parse_wave_wide_hashes(Some("max:4")).is_empty());
        assert_eq!(
            parse_wave_wide_hashes(Some("D3E5B737EA7CC150, 71883e40620a567a, bad")),
            vec!["d3e5b737ea7cc150".to_owned(), "71883e40620a567a".to_owned()]
        );
    }

    #[test]
    fn water_licm_targets_only_two_digests_without_invalidating_normal_shaders() {
        let fake_dxbc = |digest: [u8; 16]| {
            let mut out = vec![0u8; 32];
            out[0..4].copy_from_slice(b"DXBC");
            out[4..20].copy_from_slice(&digest);
            out[24..28].copy_from_slice(&32u32.to_le_bytes());
            out
        };
        let base = [0x42u8; 32];
        let normal = fake_dxbc([0x11; 16]);
        let tiled = fake_dxbc([
            0x24, 0x12, 0x6c, 0x14, 0xdc, 0x76, 0x19, 0xb0, 0x82, 0xef, 0x57, 0x12, 0x96, 0x03, 0x88, 0x90,
        ]);
        let local = fake_dxbc([
            0x70, 0x99, 0xa5, 0x7f, 0xde, 0xd1, 0x42, 0x61, 0x3b, 0x44, 0xf4, 0x10, 0x46, 0x3d, 0x6b, 0xe6,
        ]);
        assert_eq!(
            shader_key_for(base, &normal, false, false),
            shader_key_for(base, &normal, false, true),
            "normal shader key must not change between VICTORY_WATER_LICM=0 and 1"
        );
        assert_ne!(
            shader_key_for(base, &tiled, false, false),
            shader_key_for(base, &tiled, false, true),
            "TILED water shader must keep separate cache keys for LICM=0 and 1"
        );
        assert_ne!(
            shader_key_for(base, &local, false, false),
            shader_key_for(base, &local, false, true),
            "LOCAL_LIGHTS water shader must keep separate cache keys for LICM=0 and 1"
        );
    }
}
