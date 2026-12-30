use std::sync::Arc;

/// How a request treats end-of-sequence tokens.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EosPolicy {
    /// Do not stop on model EOS tokens.
    Ignore,
    /// Use the model executor's configured EOS set.
    #[default]
    ModelDefault,
    /// Use this protocol-provided primary EOS ID; secondary EOS IDs arrive
    /// in the request's explicit stop-token set.
    Token(u32),
}

/// Request-scoped token stopping policy.
///
/// The vLLM primary EOS has no `stop_reason`; other matches, including
/// secondary EOS IDs lowered into the explicit stop set, report the token ID.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StopPolicy {
    eos: EosPolicy,
    /// Sorted and deduplicated explicit stop IDs.
    ///
    /// Requests clone this policy while building a plan and sending it to
    /// worker ranks. Keeping the normalized set behind an `Arc` makes those
    /// clones cheap and lets classification use binary search for large stop
    /// sets without regressing the common one-ID case.
    token_ids: Arc<[u32]>,
}

impl StopPolicy {
    /// Build a policy from wire-provided stop IDs.
    ///
    /// Normalization happens once at the request boundary. Internal copies can
    /// then share the immutable slice instead of repeatedly sorting, deduping,
    /// or cloning the caller's vector.
    #[must_use]
    pub fn new(eos: EosPolicy, mut token_ids: Vec<u32>) -> Self {
        token_ids.sort_unstable();
        token_ids.dedup();
        Self {
            eos,
            token_ids: token_ids.into(),
        }
    }

    /// A constrained request must terminate with grammar EOS, never an early
    /// non-model stop token. Output-length limits still report Length.
    pub fn validate_grammar_eos(
        &self,
        eos: u32,
        is_model_eos: impl Fn(u32) -> bool,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            match self.eos {
                EosPolicy::Ignore => false,
                EosPolicy::ModelDefault => is_model_eos(eos),
                EosPolicy::Token(id) =>
                    is_model_eos(id) && self.classify(eos, &is_model_eos).is_some(),
            },
            "disabled or non-model primary EOS with structured outputs"
        );
        anyhow::ensure!(
            self.token_ids.iter().all(|&id| is_model_eos(id)),
            "custom stop token IDs with structured outputs"
        );
        Ok(())
    }

    /// Classify a token using vLLM's priority: EOS first, then the request's
    /// explicit stop-token set.
    #[must_use]
    pub fn classify(
        &self,
        token_id: u32,
        is_model_eos: impl FnOnce(u32) -> bool,
    ) -> Option<StopCause> {
        let is_primary_eos = match self.eos {
            EosPolicy::Ignore => false,
            EosPolicy::ModelDefault => is_model_eos(token_id),
            EosPolicy::Token(eos_token_id) => token_id == eos_token_id,
        };

        if is_primary_eos {
            Some(StopCause::Eos(token_id))
        } else if self.token_ids.binary_search(&token_id).is_ok() {
            Some(StopCause::Token(token_id))
        } else {
            None
        }
    }
}

/// The token-level cause of a normal stop finish.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StopCause {
    /// A primary or model-default EOS token.
    Eos(u32),
    /// A token from the request's explicit stop-token set.
    Token(u32),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grammar_requires_an_enabled_model_eos_and_no_custom_stops() {
        let valid = |policy: StopPolicy| {
            policy
                .validate_grammar_eos(7, |id| matches!(id, 7 | 8))
                .is_ok()
        };
        assert!(valid(StopPolicy::default()));
        assert!(valid(StopPolicy::new(EosPolicy::Token(7), vec![8])));
        assert!(!valid(StopPolicy::new(EosPolicy::Token(32), vec![7])));
        assert!(!valid(StopPolicy::new(EosPolicy::Ignore, vec![7])));
        assert!(!valid(StopPolicy::new(EosPolicy::ModelDefault, vec![32])));
    }

    #[test]
    fn model_default_classifies_model_eos() {
        let policy = StopPolicy::default();

        assert_eq!(
            policy.classify(99, |token_id| token_id == 99),
            Some(StopCause::Eos(99))
        );
    }

    #[test]
    fn ignored_eos_does_not_disable_an_explicit_stop() {
        let policy = StopPolicy::new(EosPolicy::Ignore, vec![99]);

        assert_eq!(
            policy.classify(99, |token_id| token_id == 99),
            Some(StopCause::Token(99))
        );
    }

    #[test]
    fn normalizes_unsorted_duplicate_stop_ids() {
        let policy = StopPolicy::new(EosPolicy::Ignore, vec![7, 3, 7, 1]);

        assert_eq!(policy.classify(1, |_| false), Some(StopCause::Token(1)));
        assert_eq!(policy.classify(3, |_| false), Some(StopCause::Token(3)));
        assert_eq!(policy.classify(7, |_| false), Some(StopCause::Token(7)));
        assert!(policy.classify(8, |_| false).is_none());
    }

    #[test]
    fn model_eos_has_priority_over_explicit_stop() {
        let policy = StopPolicy::new(EosPolicy::ModelDefault, vec![99]);

        assert_eq!(
            policy.classify(99, |token_id| token_id == 99),
            Some(StopCause::Eos(99))
        );
    }

    #[test]
    fn primary_eos_keeps_secondary_model_eos_as_token_stop() {
        let policy = StopPolicy::new(EosPolicy::Token(1), vec![1, 2]);

        assert_eq!(policy.classify(1, |_| true), Some(StopCause::Eos(1)));
        assert_eq!(policy.classify(2, |_| true), Some(StopCause::Token(2)));
        assert_eq!(policy.classify(3, |_| true), None);
    }
}
