//! Rows of the next window for each lane.
use super::SMALL;
use anyhow::{ensure, Result};

/// Prompt rows that are read at once while others are being answered, where
/// the graph cannot stop between two layers. On an M5
/// Ultra the answers stop for up to 0.17 seconds, with 512 rows for 0.12, but
/// a row costs much less in the larger window.
pub const PIECE: usize = 1024;

/// Where the graph can stop between two layers, answers wait about this many
/// seconds for each part, however many rows are read. A part can take a fifth
/// longer than planned, and no pause should be longer than 0.35 seconds.
const PAUSE: f64 = 0.27;

/// A window costs as much as this many rows before its first one.
const FIXED: usize = 450;

/// Seconds for one row in one layer on the slowest Mac that was measured, an M5
/// Max. Others are known after their first part.
const ROW: f64 = 0.0000051;

/// So many prompts of up to a piece are read at once while others are being
/// answered: a window costs a lot before its first row.
const TOGETHER: usize = 3;

/// Attention answers the rows of a large window in groups of this size, from
/// the lane's first row on, and rounds by group.
pub const GROUP: usize = 4;

/// Running answers get this share of the time while others read.
const SHARE: f64 = 0.28;

/// The last few times of one kind of window. The middle one is typical, so a
/// single slow window changes nothing once three are known.
#[derive(Default)]
struct Recent(std::collections::VecDeque<f64>);

impl Recent {
    fn add(&mut self, seconds: f64) {
        self.0.truncate(4);
        self.0.push_front(seconds);
    }

    fn most(&self) -> Option<f64> {
        self.0.iter().copied().reduce(f64::max)
    }

    fn typical(&self) -> f64 {
        let mut all: Vec<_> = self.0.iter().copied().collect();
        all.sort_by(f64::total_cmp);
        all.get(all.len() / 2).copied().unwrap_or(0.0)
    }
}

/// How long running answers go on before the next piece of a prompt is read.
#[derive(Default)]
pub struct Pace {
    pieces: Recent,
    answers: Recent,
    /// Seconds for one row in one layer, for windows that are read in parts:
    /// small and large ones. Small ones cost less than `FIXED` says, so they
    /// must not make the next large one look faster.
    rows: [Recent; 2],
    /// Seconds for the answers after the last piece, and their windows so far.
    owed: f64,
    answered: usize,
}

impl Pace {
    /// One window at least, then as many as it takes to fill their share.
    pub fn owes(&self) -> bool {
        self.answered == 0 || self.answered as f64 * self.answers.typical() < self.owed
    }

    /// A window with answers took so long, with its drafts.
    pub fn answered(&mut self, seconds: f64) {
        self.answers.add(seconds);
        self.answered += 1;
    }

    /// How many of the `left` layers of a window to run at once, so that the
    /// answers wait equally long, and not too long, for each part.
    pub fn layers(&self, rows: usize, left: usize) -> usize {
        let known = |large: bool| self.rows[usize::from(large)].most();
        let large = 2 * rows >= super::WINDOW;
        let row = known(large).unwrap_or_else(|| known(!large).unwrap_or(ROW).max(ROW));
        let all = row * ((rows + FIXED) * left) as f64;
        left.div_ceil((all / PAUSE).ceil().max(1.0) as usize)
    }

    /// So many layers of a window took so long.
    pub fn ran(&mut self, rows: usize, layers: usize, seconds: f64) {
        let large = usize::from(2 * rows >= super::WINDOW);
        self.rows[large].add(seconds / ((rows + FIXED) * layers) as f64);
    }

    /// Part of a prompt was read, while others were being answered or not.
    pub fn read(&mut self, seconds: f64, beside: bool) {
        self.answered = 0;
        self.owed = 0.0;
        if beside {
            self.pieces.add(seconds);
            self.owed = seconds.min(self.pieces.typical()) * SHARE / (1.0 - SHARE);
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Demand {
    /// The last sampled token and the proposals after it.
    Decode(usize),
    /// How many rows of the prompt this request has read, how many follow up
    /// to its next saved row, and how many up to its end.
    Prefill(usize, usize, usize),
    /// It is in a window that has stopped between two layers.
    Held,
}

/// How many of the next `rows` prompt rows to read at once where `room` fit,
/// after `read` ones. The same prompt must not round differently because of
/// what else is running, so a part ends where a group of the whole reading
/// does, and neither the part nor the rest is a small window. 0: not worth a
/// part.
fn part(read: usize, rows: usize, room: usize) -> usize {
    if rows <= room {
        return rows;
    }
    let end = read + room.min(rows.saturating_sub(SMALL + 1));
    let n = (end - end % GROUP).saturating_sub(read);
    if n > SMALL { n } else { 0 }
}

/// In windows of up to `SMALL` rows no row depends on the others, larger ones
/// round differently. An answer must not depend on what else is running, so
/// answers never share a window with a long prompt: they take turns.
///
/// The answers go first if they are `owed` a window. The prompt of lane `first`
/// comes before the others, and those shortest remainder first, so that one is
/// finished before the next one starts.
///
/// `parts`: a window can stop between two layers for the answers, so a long
/// prompt is read in large windows also beside them.
pub fn allot(
    demand: &[Demand],
    first: Option<usize>,
    owed: bool,
    parts: bool,
    capacity: usize,
) -> Result<Vec<usize>> {
    let mut rows = vec![0; demand.len()];
    let mut prompts = Vec::new();
    let mut answers = Vec::new();
    for (lane, &d) in demand.iter().enumerate() {
        match d {
            Demand::Decode(n) => answers.push((n, lane)),
            Demand::Held => (),
            Demand::Prefill(read, n, all) => prompts.push((first != Some(lane), all, lane, read, n)),
        }
    }
    prompts.sort_unstable();
    let mut left = SMALL.min(capacity);
    if !answers.is_empty() && (prompts.is_empty() || owed) {
        for (n, lane) in answers {
            ensure!(n <= left, "Qwen4 window cannot progress every slot");
            rows[lane] = n;
            left -= n;
        }
    } else if prompts.first().is_some_and(|p| p.4 > SMALL) {
        // They come shortest first, unless a long one had to wait.
        let short = prompts.iter().take_while(|p| p.1 <= PIECE).count();
        if answers.is_empty() {
            left = capacity;
            // Short ones do not wait for rows of a long one in their window.
            if short > 0 {
                prompts.truncate(short);
            }
        } else {
            prompts.truncate(short.clamp(1, TOGETHER));
            left = if parts { super::WINDOW } else { prompts.len() * PIECE }.min(capacity);
        }
        prompts.retain(|p| p.4 > SMALL);
        for (i, (.., lane, read, n)) in prompts.into_iter().enumerate() {
            rows[lane] = match part(read, n, left) {
                // Only a very small context has no room for a part.
                0 if i == 0 => n.min(left),
                n => n,
            };
            left -= rows[lane];
            // A wide window is for one prompt. Others only fill a normal one.
            left = left.min(super::WINDOW.saturating_sub(rows.iter().sum()));
        }
        return Ok(rows);
    }
    // Short prompts come along where they fit.
    for (.., lane, _, n) in prompts {
        if n <= left {
            rows[lane] = n;
            left -= n;
        }
    }
    ensure!(rows.iter().any(|&n| n != 0), "empty Qwen4 window");
    Ok(rows)
}
