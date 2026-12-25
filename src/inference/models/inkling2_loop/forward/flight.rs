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
    fn commit(&mut self, mut command: CommandEncoder) -> Result<()> {
        while self.sent.len() >= AHEAD {
            let oldest = self.sent.pop_front().context("lost prompt visit")?;
            oldest.wait_until_completed()?;
        }
        command.commit();
        self.sent.push_back(command);
        Ok(())
    }

    /// A whole visit, which the GPU checks itself.
    pub(super) fn send(&mut self, command: CommandEncoder, slot: usize) -> Result<()> {
        self.commit(command)?;
        self.slots.push(slot);
        Ok(())
    }

    /// Half a visit, which the CPU checks next. Nothing is under way then.
    pub(super) fn finish(&mut self, command: CommandEncoder) -> Result<()> {
        self.commit(command)?;
        self.settle()
    }

    /// Wait for all. The first error of the GPU counts.
    pub(super) fn settle(&mut self) -> Result<()> {
        let mut result = Ok(());
        for command in std::mem::take(&mut self.sent) {
            result = result.and(command.wait_until_completed());
        }
        Ok(result?)
    }

    /// Whether the last visit was this one and has not landed.
    pub(super) fn holds(&self, slot: usize) -> bool {
        self.slots.last() == Some(&slot)
    }

    /// Wait for all, and name the slots of the visits.
    pub(super) fn land(&mut self) -> Result<Vec<usize>> {
        self.settle()?;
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
