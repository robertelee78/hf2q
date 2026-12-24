use mlx_native::MlxBuffer;

use super::cache::Deepseek4Cache;
use super::layer_plan::Route0731;

pub(super) fn read_f32(buffer: &MlxBuffer, label: &str) -> Vec<f32> {
    buffer
        .as_logical_slice::<f32>()
        .unwrap_or_else(|error| panic!("read {label}: {error}"))
        .to_vec()
}

pub(super) fn assert_exact_f32(label: &str, expected: &[f32], actual: &[f32]) {
    assert_eq!(expected.len(), actual.len(), "{label} length differs");
    let mismatch = expected
        .iter()
        .zip(actual)
        .enumerate()
        .find(|(_, (expected, actual))| expected.to_bits() != actual.to_bits())
        .map(|(index, (expected, actual))| (index, *expected, *actual));
    assert!(mismatch.is_none(), "{label} differs: {mismatch:?}");
}

fn valid_row_bytes(buffer: &MlxBuffer, rows: usize, label: &str) -> usize {
    let row_elements = buffer.shape()[1..]
        .iter()
        .try_fold(1_usize, |total, &dimension| total.checked_mul(dimension))
        .unwrap_or_else(|| panic!("{label} row size overflow"));
    rows.checked_mul(row_elements)
        .and_then(|elements| elements.checked_mul(buffer.dtype().size_of()))
        .unwrap_or_else(|| panic!("{label} byte size overflow"))
}

fn assert_buffer_prefix_exact(
    label: &str,
    expected: &MlxBuffer,
    actual: &MlxBuffer,
    valid_bytes: usize,
) {
    assert_eq!(expected.dtype(), actual.dtype(), "{label} dtype differs");
    assert_eq!(expected.shape(), actual.shape(), "{label} shape differs");
    assert!(
        valid_bytes <= expected.data_byte_len() && valid_bytes <= actual.data_byte_len(),
        "{label} valid byte bound exceeds allocation"
    );
    let expected = &expected
        .as_logical_slice::<u8>()
        .unwrap_or_else(|error| panic!("read expected {label}: {error}"))[..valid_bytes];
    let actual = &actual
        .as_logical_slice::<u8>()
        .unwrap_or_else(|error| panic!("read actual {label}: {error}"))[..valid_bytes];
    let mismatch = expected
        .iter()
        .zip(actual)
        .position(|(expected, actual)| expected != actual);
    assert!(mismatch.is_none(), "{label} differs at byte {mismatch:?}");
}

fn assert_optional_buffer_exact(
    label: &str,
    expected: Option<&MlxBuffer>,
    actual: Option<&MlxBuffer>,
    valid_bytes: usize,
) {
    match (expected, actual) {
        (Some(expected), Some(actual)) => {
            assert_buffer_prefix_exact(label, expected, actual, valid_bytes)
        }
        (None, None) => assert_eq!(valid_bytes, 0, "{label} unexpectedly has valid bytes"),
        _ => panic!("{label} optional-buffer presence differs"),
    }
}

pub(super) fn assert_cache_exact(label: &str, expected: &Deepseek4Cache, actual: &Deepseek4Cache) {
    assert_eq!(
        expected.position(),
        actual.position(),
        "{label} cursor differs"
    );
    assert_eq!(
        expected.capacity(),
        actual.capacity(),
        "{label} capacity differs"
    );
    assert_eq!(expected.plan, actual.plan, "{label} plan differs");
    assert_eq!(
        expected.is_poisoned(),
        actual.is_poisoned(),
        "{label} poison state differs"
    );

    let position = expected.position();
    for (layer_index, ((layer_plan, expected), actual)) in expected
        .plan
        .layers
        .iter()
        .zip(expected.layers())
        .zip(actual.layers())
        .enumerate()
    {
        let window_rows = position.min(expected.window_kv.shape()[0]);
        assert_buffer_prefix_exact(
            &format!("{label} layer {layer_index} window"),
            &expected.window_kv,
            &actual.window_kv,
            valid_row_bytes(&expected.window_kv, window_rows, "window"),
        );
        let (compressed_rows, indexer_rows) = match layer_plan.route {
            Route0731::Window => (0, 0),
            Route0731::Indexed => (position / 4, position / 4),
            Route0731::Dense => (position / 128, 0),
        };
        let compressed_bytes = expected.compressed_kv.as_ref().map_or(0, |buffer| {
            valid_row_bytes(buffer, compressed_rows, "compressed KV")
        });
        assert_optional_buffer_exact(
            &format!("{label} layer {layer_index} compressed"),
            expected.compressed_kv.as_ref(),
            actual.compressed_kv.as_ref(),
            compressed_bytes,
        );
        let indexer_bytes = expected.indexer_kv.as_ref().map_or(0, |buffer| {
            valid_row_bytes(buffer, indexer_rows, "indexer KV")
        });
        assert_optional_buffer_exact(
            &format!("{label} layer {layer_index} indexer"),
            expected.indexer_kv.as_ref(),
            actual.indexer_kv.as_ref(),
            indexer_bytes,
        );
        for (kind, expected, actual) in [
            (
                "main KV state",
                expected.main_kv_state.as_ref(),
                actual.main_kv_state.as_ref(),
            ),
            (
                "main score state",
                expected.main_score_state.as_ref(),
                actual.main_score_state.as_ref(),
            ),
            (
                "indexer KV state",
                expected.indexer_kv_state.as_ref(),
                actual.indexer_kv_state.as_ref(),
            ),
            (
                "indexer score state",
                expected.indexer_score_state.as_ref(),
                actual.indexer_score_state.as_ref(),
            ),
        ] {
            let valid_bytes = expected.map_or(0, MlxBuffer::data_byte_len);
            assert_optional_buffer_exact(
                &format!("{label} layer {layer_index} {kind}"),
                expected,
                actual,
                valid_bytes,
            );
        }
    }
}
