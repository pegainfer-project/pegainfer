use anyhow::Result;
use pegainfer_frontend::slot_scheduler::SlotExecutor;

use super::Model;
use super::ModelOptions;
use super::TokenInput;

impl SlotExecutor for Model {
    const BACKEND: &'static str = "Ascend";

    fn options(&self) -> ModelOptions {
        Self::options(self)
    }
    fn vocab_size(&self) -> usize {
        Self::vocab_size(self)
    }
    fn eos_ids(&self) -> &[u32] {
        Self::eos_ids(self)
    }
    fn reset_slot(&mut self, slot: usize) -> Result<()> {
        Self::reset_slot(self, slot)
    }
    fn forward(&mut self, input: &[TokenInput], outputs: &[usize]) -> Result<Vec<u32>> {
        Self::forward(self, input, outputs)
    }
}
