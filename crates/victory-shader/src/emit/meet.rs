//! `VICTORY_GROUP_SYNC=3`: group barriers that not every thread of the group reaches.
//!
//! The host's barrier waits for every thread of the group, the console's for every wave that
//! has not ended. Two kinds of barrier come to stand where the host's would wait for ever
//! (seen on Mesa's Intel driver as a GPU hang):
//! - the title's own, as in `if (id < count) { ...; barrier; ... }`;
//! - the ones the translation adds for the two host waves of one console wave64. In a group of
//!   several console waves each of those branches on its own.
//!
//! Those become waits in shared memory. Each host wave counts the meetings it came to. At a
//! meeting of the first kind it waits until every other host wave has come to as many or has
//! ended, at one of the second kind until its other half has come to as many. Every wait ends
//! after [`SPINS`] looks: a wrong value is better than a hung GPU.
//!
//! Intel's GPUs before Xe2 run two waves on a pair of EUs in step: one that branches past the
//! code the other runs goes through it too, with its lanes off, and gets to say nothing until
//! both are out. So a wave with no more barriers to come says so before the branch that takes
//! it away from them, not where it ends.

use std::collections::HashSet;

use super::bitcode::{Attr, Bin, Cast, Rmw, Term, V, pred};
use super::shader::{Shader, flags};

/// (About 0.1 us each on a Meteor Lake GPU.)
const SPINS: u32 = 1 << 15;
/// In a wave's count of the title's barriers: the wave has ended.
const ENDED: u32 = 1 << 30;

/// Replaces the barriers of a compute shader that not all threads are sure to reach equally
/// often. `title`: the barriers that are the title's. `base`: in a program whose console
/// wave64s are two host waves of 32, the first console thread of this host wave.
pub(super) fn lower(s: &mut Shader, title: &HashSet<u32>, base: Option<V>) {
    let Some(threads) = s.threads else { return };
    let group = threads[0] * threads[1] * threads[2];
    let uneven = s.m.uneven_blocks();
    let waits = s.m.waits();
    // The console counts all of a wave's barriers alike, so all of them or none.
    let titles = waits.iter().any(|&(b, id, _)| uneven[b] && title.contains(&id));
    let chosen: Vec<_> = waits
        .into_iter()
        .filter(|&(b, id, _)| {
            if title.contains(&id) {
                titles
            } else {
                // (One console wave: its halves take every wave-wide branch together.)
                uneven[b] && group > 64 && base.is_some()
            }
        })
        .collect();
    let waves = if base.is_some() { group.div_ceil(32) } else { group.div_ceil(4) };
    let dwords = 2 * waves + 1;
    if chosen.is_empty() || group < 8 || s.lds_dwords + dwords > 8192 {
        return;
    }
    s.flags |= flags::WAVE_OPS;
    let (e, i32t) = (s.entry, s.t.i32);
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let fence = |s: &mut Shader, at: usize, mode: u32| {
        let (mode, void) = (s.m.i32(mode), s.t.void);
        s.op(at, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    };
    let first = |s: &mut Shader, at: usize| {
        let i1 = s.t.i1;
        s.op(at, "waveIsFirstLane", Attr::NoUnwind, i1, 110, &[])
    };
    let zero = k(s, 0);
    let one = k(s, 1);

    // Dwords 0.. count a wave's meetings with its other half, `waves`.. the title's barriers;
    // the last one numbers the waves.
    let arr = s.m.array(dwords, i32t);
    let lds = s.m.global("meet", arr, 3);
    let flat = s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
    let n = k(s, dwords);
    let inside = s.m.cmp(e, pred::IULT, flat, n);
    let i = s.m.select(e, inside, flat, zero);
    let p = s.m.element(e, lds, i);
    s.m.store(e, p, zero);
    fence(s, e, 9);
    let (me, total) = match base {
        Some(base) => {
            let five = k(s, 5);
            (s.m.bin(e, Bin::LShr, base, five), k(s, waves))
        }
        None => {
            let last = k(s, dwords - 1);
            let p = s.m.element(e, lds, last);
            let f = first(s, e);
            let add = s.m.select(e, f, one, zero);
            let old = s.m.atomic(e, Rmw::Add, p, add);
            let me = s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[old]);
            fence(s, e, 9);
            (me, s.m.load(e, p))
        }
    };
    let titles_at = k(s, waves);
    let mine_title = s.m.bin(e, Bin::Add, me, titles_at);
    let other = s.m.bin(e, Bin::Xor, me, one);
    let after = s.m.bin(e, Bin::Add, other, one);
    let short = s.m.cmp(e, pred::IULT, total, after);
    let other_end = s.m.select(e, short, total, after);
    let title_end = s.m.bin(e, Bin::Add, total, titles_at);
    let count_bits = k(s, ENDED - 1);
    let spins = k(s, SPINS);

    if titles {
        let ended = k(s, ENDED);
        let mark = |s: &mut Shader, b: usize, bits: V| {
            fence(s, b, 8);
            let p = s.m.element(b, lds, mine_title);
            s.m.atomic(b, Rmw::Or, p, bits);
        };
        for (b, cond, when) in s.m.leavings(title) {
            let (i1, f) = (s.t.i1, s.m.bool(!when));
            let stays = s.m.cmp(b, pred::NE, cond, f);
            let any = s.op(b, "waveAnyTrue", Attr::NoUnwind, i1, 113, &[stays]);
            let bits = s.m.select(b, any, zero, ended);
            mark(s, b, bits);
        }
        for b in s.m.returns() {
            mark(s, b, ended);
        }
    }

    for (_, id, mode) in chosen {
        let (mine, from, to) = if title.contains(&id) {
            (mine_title, titles_at, title_end)
        } else {
            (me, other, other_end)
        };
        let Some((at, tail)) = s.m.cut_out(id) else { continue };
        let (arrive, look, see) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
        let join = s.m.new_block();
        fence(s, at, mode & !1);
        let f = first(s, at);
        s.m.terminate(at, Term::CondBr(f, arrive, join));
        let p = s.m.element(arrive, lds, mine);
        let old = s.m.atomic(arrive, Rmw::Add, p, one);
        let old = s.m.bin(arrive, Bin::And, old, count_bits);
        let count = s.m.bin(arrive, Bin::Add, old, one);
        s.m.terminate(arrive, Term::Br(look));
        // One wave after the other, until each has come.
        let (wave, looks) = (s.m.phi(look, i32t), s.m.phi(look, i32t));
        let all = s.m.cmp(look, pred::IUGE, wave, to);
        let tired = s.m.cmp(look, pred::IUGE, looks, spins);
        let stop = s.m.bin(look, Bin::Or, all, tired);
        s.m.terminate(look, Term::CondBr(stop, join, see));
        let p = s.m.element(see, lds, wave);
        let theirs = s.m.atomic(see, Rmw::Or, p, zero);
        let came = s.m.cmp(see, pred::IUGE, theirs, count);
        let step = s.m.cast(see, Cast::ZExt, came, i32t);
        let next = s.m.bin(see, Bin::Add, wave, step);
        let looked = s.m.bin(see, Bin::Add, looks, one);
        s.m.terminate(see, Term::Br(look));
        s.m.set_phi(wave, vec![(from, arrive), (next, see)]);
        s.m.set_phi(looks, vec![(zero, arrive), (looked, see)]);
        fence(s, join, mode & !1);
        s.m.terminate(join, Term::Br(tail));
    }
}
