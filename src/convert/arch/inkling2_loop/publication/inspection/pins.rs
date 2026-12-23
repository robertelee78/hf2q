//! C2 #1064 at 6683d658: all 1290 GGUF tensors compared to H. Hash sorted
//! (destination, NUL, lowercase payload SHA256) records; separately pin the
//! serialized GGUF header, including the token map, shapes and tensor offsets.
use super::*;

fn pins(component: Component) -> (&'static str, &'static str) {
    match component {
        Component::Vision => (
            "f93edb654fffe3a4e4e86696c7934501d3a800e3204efa3249a6a992975691f3",
            "0dda71ac59cc1479680919926325893630a177b17cd3eac7cec9f67b0ce58aa0",
        ),
        Component::Mtp => (
            "8e2a51a617cec5ba69018410fe4d253ac2d62a385473bc940968098501dc420b",
            "9f74bf9423ce0a6fafe01d8418e6536ce75b430add7c6f8c86d35e2f90bbbb27",
        ),
        Component::Text => (
            "eb40ce7fa141dfb933d0077081f7b9131a5f60d5a6d800f139b94705f658ac6a",
            "099a9c654c7da3268e2c916b2f012da1e80660e97891322b7e2311cfa25d6675",
        ),
    }
}

// Canonicalize only independently checked, generation-dependent GGUF strings.
// Preserve key and type. Each complete encoding must occur exactly once.
fn canonical(header: &mut Vec<u8>, key: &str, value: &str) -> Result<()> {
    let mut field = Vec::with_capacity(20 + key.len() + value.len());
    field.extend((key.len() as u64).to_le_bytes());
    field.extend(key.as_bytes());
    field.extend(8_u32.to_le_bytes()); // GGUF_TYPE_STRING
    let length = field.len();
    field.extend((value.len() as u64).to_le_bytes());
    field.extend(value.as_bytes());
    let mut matches = header
        .windows(field.len())
        .enumerate()
        .filter_map(|(i, w)| (w == field).then_some(i));
    let start = matches
        .next()
        .with_context(|| format!("missing binding {key}"))?;
    ensure!(matches.next().is_none(), "ambiguous binding {key}");
    header[start + length..start + length + 8].fill(0);
    header.drain(start + length + 8..start + field.len());
    Ok(())
}

pub(super) fn check(
    file: &File,
    gguf: &GgufFile,
    component: Component,
    entries: &[StoredTensor],
) -> Result<()> {
    let (payload, directory) = pins(component);
    let mut ordered: Vec<_> = entries.iter().collect();
    ordered.sort_unstable_by_key(|e| e.name.as_str());
    let mut hash = Sha256::new();
    for entry in ordered {
        hash.update(entry.name.as_bytes());
        hash.update([0]);
        hash.update(entry.sha256.as_bytes());
    }
    ensure!(
        hex::encode(hash.finalize()) == payload,
        "{component:?}: non-H tensor payloads"
    );
    let size = gguf
        .shard_info(0)
        .context("missing GGUF header")?
        .tensor_data_offset;
    ensure!(size <= 32 << 20, "oversized Inkling directory");
    let mut header = vec![0; size as usize];
    file.read_exact_at(&mut header, 0)?;
    ensure!(
        gguf.metadata_string(KEY_PRODUCER_VERSION) == Some(PRODUCER),
        "wrong Inkling producer"
    );
    let mut bind = |key| {
        canonical(
            &mut header,
            key,
            gguf.metadata_string(key).context("missing binding")?,
        )
    };
    bind(KEY_PAIR_GENERATION)?;
    bind(KEY_PRODUCER_VERSION)?;
    if component == Component::Text {
        bind(KEY_MMPROJ_SHA256)?;
        bind(MTP_SHA)?;
    }
    while header.last() == Some(&0) {
        header.pop();
    }
    ensure!(
        hex::encode(Sha256::digest(&header)) == directory,
        "{component:?}: non-H GGUF directory"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalization_binds_exact_key_and_value_and_rejects_duplicates() -> Result<()> {
        let mut header = b"prefix\x01\0\0\0\0\0\0\0k\x08\0\0\0\x03\0\0\0\0\0\0\0abcsuffix".to_vec();
        assert!(canonical(&mut header, "k", "abd").is_err());
        assert!(canonical(&mut header.repeat(2), "k", "abc").is_err());
        canonical(&mut header, "k", "abc")?;
        assert_eq!(
            header,
            b"prefix\x01\0\0\0\0\0\0\0k\x08\0\0\0\0\0\0\0\0\0\0\0suffix"
        );
        Ok(())
    }
}
