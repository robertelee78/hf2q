//! The draft block's input, and its way through a prompt.

use super::{
    block::{Branch, Run, Span, Streams},
    gpu::Size,
    load::Block,
    ATTN, B, LAYERS, QSA_IN,
};
use anyhow::Result;

/// The draft's input matrix reads a token's embedding and, after it, one
/// stream. Here it is two matrices: the first product is the same for all four
/// streams.
pub(super) const INPUT: &str = "nextn.eh_proj.weight";

impl Run<'_, '_, '_> {
    /// Draft input rows: `next` embeddings with the target's last streams.
    fn fuse(&mut self, w: &Block, next: (&B, usize), hidden: (&B, usize), row: usize, rows: usize, cut: [bool; 2]) -> Result<()> {
        let [cut, half] = cut;
        // `Pass::run` counts in numbers of the buffer's type, F32.
        let size = if half { 2 } else { 1 };
        self.pass.run(
            if half { "q4_fuse_half" } else { "q4_fuse" },
            [rows, usize::from(cut), 0, 0],
            &[
                (1, next.0, next.1 * 2048),
                (2, hidden.0, hidden.1 * 8192),
                (3, &w.get("nextn.enorm.weight")?.data, 0),
                (4, &w.get("nextn.hnorm.weight")?.data, 0),
                (5, &self.s.b["next"], row * 2048 / size),
                (6, &self.s.b["fused"], row * 8192 / size),
                (7, &self.s.b[Branch::Experts.planes().1], row * 4),
            ],
            Size::Groups(rows, 1, 256),
        )
    }

    /// The streams in `at` of the rows that `fuse` has written. What the
    /// embedding adds to all of them is left pending, like a layer's branch.
    fn join(&mut self, w: &Block, at: &'static str, rows: usize, half: bool) -> Result<Streams> {
        let (s, w) = (self.s, w.get(INPUT)?);
        let (branch, _) = Branch::Experts.planes();
        self.pass.barrier();
        for (w, x, y, rows) in [(w.stream(0), "next", branch, rows), (w.stream(1), "fused", at, 4 * rows)] {
            if half {
                self.pass.lin_half(&w, &s.b[x], &s.b[y], rows)?;
            } else {
                self.pass.lin(&w, &s.b[x], &s.b[y], rows)?;
            }
        }
        Ok(Streams { pending: Some(Branch::Experts), ..Streams::new(at) })
    }

    /// The streams of a draft's next row in every lane.
    pub fn lead(&mut self, w: &Block) -> Result<Streams> {
        let s = self.s;
        self.fuse(w, (&s.b["embeds"], 0), (&s.b["carry"], 0), 0, self.rows, [false; 2])?;
        self.join(w, "x0", self.rows, false)
    }

    /// Let the draft block catch up with the window of `spans`, whose last
    /// streams are in `hidden`: only its keys and values are kept. This run has
    /// the draft's own spans, which trail by one row.
    pub fn trail(&mut self, w: &Block, spans: &[Span], hidden: &'static str) -> Result<()> {
        let (s, rows) = (self.s, self.rows);
        let input = w.get(INPUT)?;
        let half = self.pass.halves(input, rows);
        let cut = [self.pass.cut(&[input], 4 * rows) != 0, half];
        for (span, t) in spans.iter().zip(self.spans) {
            let mut row = t.start;
            if span.prefix != 0 {
                self.fuse(w, (&s.b["embeds"], span.start), (&s.b["first"], span.lane), row, 1, cut)?;
                row += 1;
            }
            if span.rows > 1 {
                self.fuse(w, (&s.b["embeds"], span.start + 1), (&s.b[hidden], span.start), row, span.rows - 1, cut)?;
            }
        }
        let mut x = self.join(w, "trail", rows, half)?;
        self.read(w, ATTN, &mut x, self.pass.cut(&w.all(QSA_IN)?, rows))?;
        self.heads(w, LAYERS, false)?;
        self.pass.send()
    }
}
