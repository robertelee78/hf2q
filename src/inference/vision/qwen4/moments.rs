//! F32 Welford moments for BF16 encoder rows. The merge order matters:
//! changing an input to the next BF16 projection by one ulp can change an
//! attention decision even when the norms themselves are extremely close.

#[derive(Clone, Copy, Default)]
struct Group {
    count: usize,
    mean: [f32; 4],
    m2: [f32; 4],
}

impl Group {
    fn add(&mut self, values: &[f32], reciprocal: f32) {
        self.count += 1;
        for (i, &value) in values.iter().enumerate() {
            let delta = value - self.mean[i];
            self.mean[i] = delta.mul_add(reciprocal, self.mean[i]);
            self.m2[i] = delta.mul_add(value - self.mean[i], self.m2[i]);
        }
    }

    fn merge(&mut self, other: Self) {
        if other.count == 0 {
            return;
        }
        let total = self.count + other.count;
        let fraction = other.count as f32 / total as f32;
        for i in 0..4 {
            let delta = other.mean[i] - self.mean[i];
            let step = fraction * delta;
            self.mean[i] += step;
            self.m2[i] = (delta * self.count as f32).mul_add(step, self.m2[i] + other.m2[i]);
        }
        self.count = total;
    }
}

pub(super) fn moments(row: &[f32]) -> (f32, f32) {
    debug_assert!(matches!(row.len(), 16 | 1152));
    // A chunk is sixteen eight-wide loads, with two independent groups of
    // four F32 lanes. Nine chunks require four levels of pairwise reduction.
    let mut stack = [Group::default(); 4];
    for (i, chunk) in row.chunks(128).enumerate() {
        let mut low = Group::default();
        let mut high = Group::default();
        for (j, x) in chunk.chunks_exact(8).enumerate() {
            let reciprocal = 1.0 / (j + 1) as f32;
            low.add(&x[..4], reciprocal);
            high.add(&x[4..], reciprocal);
        }
        stack[0].merge(low);
        stack[0].merge(high);
        for level in 0..(i + 1).trailing_zeros() as usize {
            let group = std::mem::take(&mut stack[level]);
            stack[level + 1].merge(group);
        }
    }
    let [mut combined, rest @ ..] = stack;
    for group in rest {
        combined.merge(group);
    }
    let mut mean = 0.;
    let mut m2 = 0.;
    let n = combined.count;
    for i in 0..4 {
        let delta = combined.mean[i] - mean;
        let fraction = n as f32 / ((i + 1) * n) as f32;
        mean = fraction.mul_add(delta, mean);
        m2 += (delta * delta * fraction).mul_add((i * n) as f32, combined.m2[i]);
    }
    (mean, m2 / row.len() as f32)
}
