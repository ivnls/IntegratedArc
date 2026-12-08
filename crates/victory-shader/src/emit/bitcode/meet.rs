//! What [`super::super::meet`] needs of a module: which blocks some threads of a group may
//! run a different number of times than others, and cutting a block in two.

use std::collections::HashSet;

use super::{Module, Op, Term, V, successors};

/// Calls that give every thread of a group the same result for the same operands.
/// shortcut: a buffer or texture is taken not to change under the group that reads it.
const SAME: [&str; 17] = [
    "dx.op.cbufferLoad",
    "dx.op.createHandle",
    "dx.op.annotateHandle",
    "dx.op.unary",
    "dx.op.binary",
    "dx.op.tertiary",
    "dx.op.quaternary",
    "dx.op.isSpecialFloat",
    "dx.op.legacyF",
    "dx.op.bitcast",
    "dx.op.dot",
    "dx.op.groupId",
    "dx.op.getDimensions",
    "dx.op.rawBufferLoad",
    "dx.op.bufferLoad",
    "dx.op.textureLoad",
    "dx.op.waveReadLaneFirst",
];

impl Module {
    /// Per block: whether it lies between a branch that threads of one group can take
    /// differently and the block where its ways join again (a loop left by such a branch lies
    /// there as a whole). Errs towards "yes".
    pub(crate) fn uneven_blocks(&self) -> Vec<bool> {
        let n = self.blocks.len();
        let (rpo, _, _) = self.analyze();
        // Post-dominators, as bitsets; n stands for the end of the program.
        let words = (n + 1).div_ceil(64);
        let mut pdom = vec![vec![u64::MAX; words]; n + 1];
        pdom[n] = vec![0; words];
        pdom[n][n / 64] |= 1 << (n % 64);
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().rev() {
                let mut new = vec![u64::MAX; words];
                let succs = successors(self.blocks[b].term);
                let ends = [n];
                for &s in if succs.is_empty() { &ends[..] } else { &succs[..] } {
                    for (w, x) in new.iter_mut().zip(&pdom[s]) {
                        *w &= x;
                    }
                }
                new[b / 64] |= 1 << (b % 64);
                if new != pdom[b] {
                    pdom[b] = new;
                    changed = true;
                }
            }
        }
        let strictly_after = |a: usize, b: usize| a != b && pdom[b][a / 64] >> (a % 64) & 1 != 0;

        let settled = self.settled_loads();
        let mut uneven = vec![false; n];
        let mut differs = vec![false; self.insts.len()];
        let mut done: HashSet<usize> = HashSet::new();
        loop {
            let mut again = false;
            for &b in &rpo {
                let block = &self.blocks[b];
                for &id in block.phis.iter().chain(&block.body) {
                    if differs[id as usize] {
                        continue;
                    }
                    let d = |v: &V| matches!(v, V::Inst(i) if differs[*i as usize]);
                    differs[id as usize] = uneven[b]
                        || match &self.insts[id as usize].op {
                            Op::Bin(_, x, y) | Op::Cmp(_, x, y) => d(x) || d(y),
                            Op::Cast(_, x) | Op::Extract(x, _) => d(x),
                            Op::Select(x, y, z) => d(x) || d(y) || d(z),
                            Op::Phi(from) => from.iter().any(|(v, _)| d(v)),
                            Op::Call(f, args) => {
                                let name = &self.funcs[*f as usize].name;
                                !SAME.iter().any(|s| name.starts_with(s)) || args.iter().any(d)
                            }
                            Op::Gep(_, p, at) => d(p) || at.iter().any(d),
                            Op::Load(p) => d(p) || !settled.contains(&id),
                            _ => true,
                        };
                    again |= differs[id as usize];
                }
                let Some(Term::CondBr(V::Inst(c), t, f)) = block.term else {
                    continue;
                };
                if t == f || !differs[c as usize] || !done.insert(b) {
                    continue;
                }
                again = true;
                let mut seen = vec![false; n];
                let mut stack = vec![t, f];
                while let Some(x) = stack.pop() {
                    if seen[x] {
                        continue;
                    }
                    seen[x] = true;
                    if strictly_after(x, b) {
                        // The ways have joined; what is chosen between them differs.
                        for &id in &self.blocks[x].phis {
                            differs[id as usize] = true;
                        }
                        continue;
                    }
                    uneven[x] = true;
                    stack.extend(successors(self.blocks[x].term).iter());
                }
            }
            if !again {
                return uneven;
            }
        }
    }

    /// The loads that follow a waiting group barrier in their block with no write to memory of
    /// the shader's own in between: threads that load one address there get one value.
    fn settled_loads(&self) -> HashSet<u32> {
        let waits: HashSet<u32> = self.waits().into_iter().map(|(_, id, _)| id).collect();
        let mut out = HashSet::new();
        for block in &self.blocks {
            let mut settled = false;
            for &id in &block.body {
                match self.insts[id as usize].op {
                    Op::Load(_) if settled => drop(out.insert(id)),
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => settled = false,
                    _ => settled |= waits.contains(&id),
                }
            }
        }
        out
    }

    /// The waiting group barriers (`dx.op.barrier` with bit 0), with their block and mode.
    pub(crate) fn waits(&self) -> Vec<(usize, u32, u32)> {
        let mut out = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            for &id in &block.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.barrier"
                    && let Some(mode) = args.get(1).and_then(|&m| self.int_value(m))
                    && mode & 1 != 0
                {
                    out.push((b, id, mode as u32));
                }
            }
        }
        out
    }

    /// The branches one way of which can still come to one of `barriers` and the other cannot:
    /// block, condition, and whether the condition leads to them.
    pub(crate) fn leavings(&self, barriers: &HashSet<u32>) -> Vec<(usize, V, bool)> {
        let has = |b: usize| self.blocks[b].body.iter().any(|id| barriers.contains(id));
        let mut reach: Vec<bool> = (0..self.blocks.len()).map(has).collect();
        let mut changed = true;
        while changed {
            changed = false;
            for b in 0..reach.len() {
                if !reach[b] && successors(self.blocks[b].term).iter().any(|&s| reach[s]) {
                    reach[b] = true;
                    changed = true;
                }
            }
        }
        let one_way = |(b, block): (usize, &super::Block)| match block.term {
            Some(Term::CondBr(c, t, f)) if reach[t] != reach[f] => Some((b, c, reach[t])),
            _ => None,
        };
        self.blocks.iter().enumerate().filter_map(one_way).collect()
    }

    pub(crate) fn returns(&self) -> Vec<usize> {
        (0..self.blocks.len())
            .filter(|&b| matches!(self.blocks[b].term, Some(Term::Ret)))
            .collect()
    }

    /// Takes instruction `id` out of its block and cuts the block there: what followed it moves
    /// to a new block, which returns. The first half is left without an end.
    pub(crate) fn cut_out(&mut self, id: u32) -> Option<(usize, usize)> {
        let b = (0..self.blocks.len()).find(|&b| self.blocks[b].body.contains(&id))?;
        let at = self.blocks[b].body.iter().position(|&i| i == id)?;
        let tail = self.new_block();
        let rest = self.blocks[b].body.split_off(at);
        self.blocks[tail].body = rest[1..].to_vec();
        self.blocks[tail].term = self.blocks[b].term.take();
        for s in successors(self.blocks[tail].term).to_vec() {
            for phi in self.blocks[s].phis.clone() {
                if let Op::Phi(from) = &mut self.insts[phi as usize].op {
                    for (_, p) in from.iter_mut().filter(|(_, p)| *p == b) {
                        *p = tail;
                    }
                }
            }
        }
        Some((b, tail))
    }
}
