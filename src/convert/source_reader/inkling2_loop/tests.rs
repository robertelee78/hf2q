use super::*;
use serde_json::json;
use std::io::Cursor;

// Header bytes only. No model fixture, sparse multi-GB file or payload read.
// The independent B1 digests require agreement on every name, dtype, shape,
// offset and group, even for a coordinated error in the catalog and reader.
fn descriptors(member: &Member, catalog: &Catalog) -> Value {
    let mut entries: Vec<_> = catalog.iter().filter(|(_, t)| member.contains(t)).collect();
    entries.sort_by_key(|(_, t)| t.dtype);
    let mut header = json!({"__metadata__": {"format": "pt"}});
    let mut offset = 0;
    for (name, tensor) in entries {
        let end = offset + tensor.byte_len();
        header[name] = json!({"dtype": tensor.dtype.name(), "shape": tensor.shape, "data_offsets": [offset, end]});
        offset = end;
    }
    header
}

fn wire(header: &Value) -> Cursor<Vec<u8>> {
    let mut bytes = vec![0; 8];
    serde_json::to_writer(&mut bytes, header).unwrap();
    bytes.resize(bytes.len().next_multiple_of(8), b' ');
    let size = (bytes.len() - 8) as u64;
    bytes[..8].copy_from_slice(&size.to_le_bytes());
    Cursor::new(bytes)
}

fn write_json(root: &Path, name: &str, value: &Value) {
    // H uses two-digit exponent spelling, including for the norm epsilons.
    let text = serde_json::to_string_pretty(value)
        .unwrap()
        .replace("1e-6", "1e-06")
        .replace("1e-5", "1e-05")
        .replace("0.00001,", "1e-05,")
        .replace("0.00001\n", "1e-05\n");
    std::fs::write(root.join(name), text + "\n").unwrap();
}

fn files(catalog: &Catalog) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    write_json(dir.path(), "config.json", &schema::configuration());
    write_json(dir.path(), "processor_config.json", &schema::processor());
    let mut map = json!({});
    for (name, tensor) in catalog {
        if tensor.component != Component::Mtp {
            map[name] = MAIN.name.into();
        }
    }
    write_json(
        dir.path(),
        "model.safetensors.index.json",
        &json!({
            "metadata":{"total_size":MAIN.tensor_bytes}, "weight_map":map
        }),
    );
    let group = |kind, mtp| {
        let mut value = schema::parameter_group(kind);
        let names = catalog
            .iter()
            .filter(|(_, t)| t.group == kind && (t.component == Component::Mtp) == mtp)
            .map(|(name, _)| Value::String(name.clone()))
            .collect();
        value["tensors"] = Value::Array(names);
        value
    };
    write_json(
        dir.path(),
        "hf_quant_config.json",
        &json!({
            "model":{"parameter_groups": schema::MODEL_GROUPS.map(|g| group(g, false))},
            "mtp":{"parameter_groups": [group(Group::Bfloat, true)]}, "quant_method":"inkling2"
        }),
    );
    dir
}

pub(crate) fn synthetic_catalog() -> Catalog {
    let dir = files(&catalog());
    let expected = inventory(dir.path()).unwrap();
    for member in [MAIN, MTP] {
        let mut reader = wire(&descriptors(&member, &expected));
        member.read_header(&mut reader, &expected).unwrap();
        assert_eq!(reader.position(), member.header_bytes as u64 + 8);
    }
    expected
}

fn inkling_catalog(root: &Path) -> Result<Catalog> {
    Ok(open_checkpoint(root)?.0)
}

#[test]
fn complete_inventory_still_requires_exact_shards() {
    let dir = files(&catalog());
    // Index and quant metadata alone are not authority for either file.
    let err = inkling_catalog(dir.path()).unwrap_err();
    assert!(err.to_string().contains(MAIN.name));
    std::fs::write(dir.path().join("foreign.safetensors"), []).unwrap();
    assert!(inkling_catalog(dir.path())
        .unwrap_err()
        .to_string()
        .contains("foreign.safetensors"));
}

#[test]
fn rejects_missing_extra_misnamed_wrong_storage_and_aliased_tensors() {
    let expected = catalog();
    let header = descriptors(&MAIN, &expected);
    let check = |key: &str, field: &str, incorrect: Value| {
        let mut changed = header.clone();
        changed[key][field] = incorrect;
        let err = MAIN.read_header(wire(&changed), &expected).unwrap_err();
        assert!(err.to_string().contains(key), "{err:#}");
    };
    check(
        "model.llm.layers.0.mlp.experts.w13_weight_scale",
        "dtype",
        json!("U8"),
    );
    check(
        "model.llm.layers.20.mlp.experts.w2_weight_scale",
        "shape",
        json!([128, 72, 36]),
    );
    check(
        "model.llm.layers.6.controllers.v.gain_weight",
        "shape",
        json!([64, 2304]),
    );
    check("model.llm.attn_res.attn_queries.4", "shape", json!([2304]));
    check("model.visual.proj_out.weight", "shape", json!([4096, 2304]));
    check(
        "model.llm.embed_norm.weight",
        "data_offsets",
        json!([1, 4609]),
    );
    let mut changed = header;
    let name = "model.llm.layers.19.mlp.experts.w13_weight_outer_scale_denominator";
    let value = changed.as_object_mut().unwrap().shift_remove(name).unwrap();
    assert!(MAIN
        .read_header(wire(&changed), &expected)
        .unwrap_err()
        .to_string()
        .contains(name));
    changed["bad.weight"] = value;
    assert!(MAIN
        .read_header(wire(&changed), &expected)
        .unwrap_err()
        .to_string()
        .contains("bad.weight"));
    let mut draft = descriptors(&MTP, &expected);
    draft["markov_head.rnn_proj.weight"]["dtype"] = json!("F32");
    assert!(MTP
        .read_header(wire(&draft), &expected)
        .unwrap_err()
        .to_string()
        .contains("markov_head.rnn_proj.weight"));
    draft["layers.3.self_attn.q_proj.weight"] = json!({});
    assert!(MTP
        .read_header(wire(&draft), &expected)
        .unwrap_err()
        .to_string()
        .contains("excess header"));
    let mut oversized = Cursor::new(u64::MAX.to_le_bytes());
    assert!(MAIN
        .read_header(&mut oversized, &expected)
        .unwrap_err()
        .to_string()
        .contains("excess header"));
}

#[test]
fn rejects_geometry_draft_confusion_and_unbound_mxfp8_override() {
    let expected = catalog();
    let dir = files(&expected);
    for (pointer, bad) in [
        ("/text_config/loop_config/is_varloop", json!(true)),
        ("/text_config/loop_config/core_start", json!(5)),
        ("/text_config/loop_config/gate_rank", json!(128)),
        ("/text_config/n_shared_experts", json!(1)),
        ("/text_config/local_layer_ids/1", json!(5)),
        ("/text_config/unpadded_vocab_size", json!(201024)),
        ("/text_config/use_value_norm_no_gamma", json!(false)),
        ("/vision_config/text_hidden_size", json!(4096)),
        ("/mtp_config/num_hidden_layers", json!(5)),
        ("/mtp_config/local_layer_ids", json!([0, 1, 2])),
        ("/mtp_config/target_layer_ids", json!([5, 23, 41, 47])),
    ] {
        let mut config = schema::configuration();
        *config.pointer_mut(pointer).unwrap() = bad;
        write_json(dir.path(), "config.json", &config);
        let field = pointer
            .trim_start_matches('/')
            .trim_end_matches("/1")
            .replace('/', ".");
        let err = inkling_catalog(dir.path()).unwrap_err();
        assert!(err.to_string().contains(&field), "{pointer}: {err:#}");
    }
    let path = dir.path().join("hf_quant_config.json");
    let original: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for (pointer, bad, reason) in [
        (
            "/model/parameter_groups/3/weight_block_shape",
            json!([1, 32]),
            "weight_block_shape",
        ),
        (
            "/model/parameter_groups/2/required_activation_quantization/scale_selection_rule",
            json!("nearest"),
            "scale_selection_rule",
        ),
        (
            "/model/parameter_groups/4/fwd_output_dtype",
            json!("bfloat16"),
            "fwd_output_dtype",
        ),
        (
            "/model/parameter_groups/4/tensors/0",
            json!("model.llm.embed.weight"),
            "embed.weight",
        ),
        (
            "/mtp/parameter_groups/0/tensors/0",
            json!("mask_embed"),
            "duplicate",
        ),
    ] {
        let mut changed = original.clone();
        *changed.pointer_mut(pointer).unwrap() = bad;
        write_json(dir.path(), "hf_quant_config.json", &changed);
        let err = groups(dir.path(), &expected).unwrap_err();
        assert!(err.to_string().contains(reason), "{pointer}: {err:#}");
    }
    std::fs::write(path, original.to_string()).unwrap();
    assert!(groups(dir.path(), &expected)
        .unwrap_err()
        .to_string()
        .contains("SHA-256"));
}
