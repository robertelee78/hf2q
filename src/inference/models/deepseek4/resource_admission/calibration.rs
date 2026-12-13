//! Observed reference, not an extrapolated measurement or artifact authentication.
//! 0731: Native 0.27.2; release test binary 503e569e752b407c3c0bc0635645115402523618b3675e5a2bf5348123d2ca1f.
//! Genuine prefixes and 287 cold/warm/cohort/history/cached-tail records; source
//! bound by the accompanying preflight to the unmodified forward allocation graph.
//! `scratch_bounds` separately closes all bucket generations for its stated
//! geometry/default profile. Larger envelopes are source-derived, not measured.

use super::{ScratchCalibration, ScratchEnvelope};

pub(super) const ARTIFACT_SHA256: &str =
    "90c9954d671535eda2a4cd4cf138a52f7491593beea5eab3e47fa277c9871147";

pub(super) const REFERENCE: ScratchCalibration = ScratchCalibration {
    bytes: 8_504_873_792,
    decode_bytes: 1_209_588_048,
    envelope: ScratchEnvelope {
        context_tokens: 524_288,
        slots: 4,
        prefill_rows: 2_048,
    },
    receipt: "4ddd2a43087f28e50109810796ef5e7d1de169690e56f2ea06d9990b3211a97c",
};

// C9a, served target without speculation, mlx-native 0.28.21 source.
// Release test 702d543b7d2396c32970ad39f1de3bab85244432c43b26e0f2bebb66e88c02af.
// `trained_joint_scratch` observes the submission-local layer pool for
// encode, replay, mixed and decode. The mixed submission was largest.
pub(super) const SERVED: ScratchCalibration = ScratchCalibration {
    bytes: 3_315_711_616,
    decode_bytes: 3_495_552,
    envelope: ScratchEnvelope {
        context_tokens: 16_384,
        slots: 4,
        prefill_rows: 8_192,
    },
    receipt: "e40bac8de2ebfa74320f4b5ca1ffb6577eb6b386188c77c5f137375a6a17870b",
};
