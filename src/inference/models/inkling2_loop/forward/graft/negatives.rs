//! Faults are edits to the actual exported file. Keep replacement bytes in
//! the log so every case (including an unexpected pass) is reproducible.
use super::*;

fn location(header: &[u8], key: &str) -> Result<usize> {
    let mut found = header
        .windows(key.len())
        .enumerate()
        .filter_map(|(i, b)| (b == key.as_bytes()).then_some(i + key.len()));
    let end = found
        .next()
        .with_context(|| format!("missing fault site {key}"))?;
    ensure!(found.next().is_none(), "ambiguous fault site {key}");
    Ok(end)
}

pub(super) fn exercise(
    log: &mut impl Write,
    bank: &[u8],
    content: &str,
    ids: &[u32],
    check: impl Fn(&[u8]) -> Result<String>,
) -> Result<()> {
    // All 96 planes are multiples of 32 bytes. The registered writer emits
    // exactly ordinal K,V without inter-plane padding or a trailer.
    let plane = ids.len() * ROW * 4;
    let start = bank.len().checked_sub(96 * plane).context("short bank")?;
    let header = &bank[..start];
    ensure!(
        sha(&bank[start..]) == content,
        "noncanonical I3 data layout"
    );
    let hash = location(header, "graft.content_sha256")? + 12;
    let mut edited = bank.to_vec();
    let mut failures = 0;
    let mut fault =
        |name: &str, offset: usize, replacement: &[u8], rehash: bool, reason: &str| -> Result<()> {
            let range = offset..offset + replacement.len();
            ensure!(
                bank[range.clone()] != *replacement,
                "ineffective {name} fault"
            );
            edited[range.clone()].copy_from_slice(replacement);
            if rehash {
                let valid = sha(&edited[start..]);
                edited[hash..hash + 64].copy_from_slice(valid.as_bytes());
            }
            let error = check(&edited).err().map(|e| format!("{e:#}"));
            let rejected = error.as_ref().is_some_and(|e| e.contains(reason));
            failures += usize::from(!rejected);
            writeln!(
                log,
                "{}",
                json!({"fault":name, "offset":offset,"replacement_hex":hex::encode(replacement),
            "recompute_content_sha256":rehash,"expected":reason,"error":error,"passed":rejected})
            )?;
            edited[range.clone()].copy_from_slice(&bank[range]);
            if rehash {
                edited[hash..hash + 64].copy_from_slice(content.as_bytes());
            }
            Ok(())
        };
    // After a GGUF key: string payload at +12, U32 at +4, first U32/I32
    // array member at +16. Visit 23 owns the second application of layer 11.
    for (name, key) in [
        ("wrong-H", "general.base_model.0.version"),
        ("source-lock", "graft.source_sha256"),
        ("oracle", "graft.oracle_sha256"),
        ("arithmetic", "graft.numeric_mode"),
        ("site", "graft.region.23.site"),
        ("coordinate-system", "graft.region.23.coordinates"),
        ("indexed-role", "graft.region.23.role"),
    ] {
        let offset = location(header, key)? + 12;
        fault(name, offset, &[bank[offset] ^ 1], false, key)?;
    }
    let checkpoint = location(header, C2)? - C2.len();
    fault("wrong-C2", checkpoint, b"0", false, "graft.quant_lane")?;
    let mut inherited = recipe(ids);
    inherited["convolution"] = json!("inherit producer history");
    let wrong_policy = sha(&serde_json::to_vec(&inherited)?);
    fault(
        "inherited-conv",
        location(header, "graft.position_config_sha256")? + 12,
        wrong_policy.as_bytes(),
        false,
        "graft.position_config_sha256",
    )?;
    for (name, key, delta, number) in [
        ("missing-visit", "graft.region_count", 4, 47u32),
        ("physical-as-visit", "graft.region.23.owner", 20, 11),
        ("wrong-layer", "graft.region.23.owner", 16, 17),
        ("shared-across-passes", "graft.region.23.consumers", 20, 35),
        ("unsigned-origin", "graft.region.23.positions", 16, 0),
        (
            "shift-live-and-images",
            "graft.region.23.real_position_base",
            4,
            ids.len() as u32,
        ),
        ("overlapping-live", "graft.region.23.real_start", 4, 0),
        ("truncate-global", "graft.region.23.real_rows", 4, 1024),
        ("local-window", "graft.region.22.real_rows", 4, 1023),
    ] {
        fault(
            name,
            location(header, key)? + delta,
            &number.to_le_bytes(),
            false,
            key,
        )?;
    }
    fault(
        "missing-loop-K",
        location(header, "graft.region.23.k")? - 1,
        b"x",
        false,
        "missing graft.region.23.k",
    )?;
    let key = start + 2 * 23 * plane;
    let sign = [bank[key + 3] ^ 0x80];
    fault(
        "corrupt-payload",
        key + 3,
        &sign,
        false,
        "graft.content_sha256",
    )?;
    fault(
        "forged-finite",
        key + 3,
        &sign,
        true,
        "replay mismatch: visit 23",
    )?;
    fault(
        "nonfinite-key",
        key,
        &f32::NAN.to_le_bytes(),
        true,
        "nonfinite region payload",
    )?;
    fault(
        "nonfinite-value",
        key + plane,
        &f32::INFINITY.to_le_bytes(),
        true,
        "nonfinite region payload",
    )?;
    ensure!(failures == 0, "{failures} failed I3 rejection cases");
    Ok(())
}
