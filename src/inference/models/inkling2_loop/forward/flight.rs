//! Prompt visits that were sent to the GPU and not waited for one by one.
use super::*;
use mlx_native::CommandEncoder;
use std::collections::VecDeque;

/// One visit runs and one waits behind it. More would not keep the GPU any
/// busier and would only delay a cancel.
const AHEAD: usize = 2;

/// All of them end before this is dropped, also after an error: the caches
/// must be quiet for a rollback.
#[derive(Default)]
pub(super) struct Flight {
    sent: VecDeque<CommandEncoder>,
    /// Cache slots of the visits since the last landing.
    slots: Vec<usize>,
}

impl Flight {
    pub(super) fn send(&mut self, mut command: CommandEncoder, slot: usize) -> Result<()> {
        command.commit();
        self.sent.push_back(command);
        self.slots.push(slot);
        if self.sent.len() > AHEAD {
            let oldest = self.sent.pop_front().context("lost prompt visit")?;
            oldest.wait_until_completed()?;
        }
        Ok(())
    }

    /// Whether the last visit was this one and has not landed.
    pub(super) fn holds(&self, slot: usize) -> bool {
        self.slots.last() == Some(&slot)
    }

    /// Wait for all, and name the slots of the visits.
    pub(super) fn land(&mut self) -> Result<Vec<usize>> {
        let mut result = Ok(());
        for command in std::mem::take(&mut self.sent) {
            result = result.and(command.wait_until_completed());
        }
        result?;
        Ok(std::mem::take(&mut self.slots))
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        for command in &self.sent {
            let _ = command.wait_until_completed();
        }
    }
}
