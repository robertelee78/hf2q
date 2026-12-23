//! The placeholder tokens of every picture look the same, so tokens alone
//! cannot say whether a stored prompt state fits a request.

use std::sync::Arc;

/// The pictures of a prompt in order: the row where each begins and a digest
/// of what it shows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PromptPictures(Arc<[(usize, [u8; 32])]>);

impl PromptPictures {
    pub fn new(pictures: impl IntoIterator<Item = (usize, [u8; 32])>) -> Self {
        Self(pictures.into_iter().collect())
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether both prompts hold the same pictures in their first `rows`
    /// rows. Together with equal tokens, a state of that length then serves
    /// either prompt, whatever pictures follow.
    pub fn same_before(&self, other: &Self, rows: usize) -> bool {
        self.before(rows) == other.before(rows)
    }

    /// The pictures of a state that ends after `rows` rows.
    pub fn until(&self, rows: usize) -> Self {
        Self(self.before(rows).into())
    }

    pub fn before(&self, rows: usize) -> &[(usize, [u8; 32])] {
        &self.0[..self.0.partition_point(|&(start, _)| start < rows)]
    }
}
