use super::*;

// B2's real panel consists of isolated probes. Reconstruct every input from
// the recipe and mapped embedding table, never from the decoder oracle tape.
#[test]
#[ignore = "requires verified B1 conversion, original B2 recipe and Metal"]
fn isolated_real_target() -> Result<()> {
    let (r, _) = recipe()?;
    let source = Source::open(&env_path("HF2Q_QWEN4_FORWARD_OFFICIAL")?)?;
    let device = MlxDevice::new()?;
    let d = DType::BF16;
    let p = Precision::Bf16;
    let cancel = AtomicBool::new(false);
    let mut graph = source.map(&device, d, 8 << 30, Some(&[1, 3]))?;
    let mut table = reader(&source, &device, p, 9, &cancel)?;
    let mut slot = cache_for(&source, &device, p, 9)?;
    let mut tape = Tape::default();
    let input = graph.embeddings([0, 1, 7, 9].map(|i| r.ids[i]).into_iter())?;
    let token = Token {
        id: r.ids[9],
        absolute: 0,
        rope: [7, 11, 13],
        valid: true,
        segment: 0,
    };
    let tokens = [token];
    tape.indices
        .insert("positions".into(), coordinates(&tokens));
    let batch = table.gather(&slot, &tokens, &cancel, || Ok(()))?;
    let slot = ReadWindow::new(&mut slot);
    for layer in [1, 3] {
        let mut updates = Updates::new();
        let mut b = Block {
            device: &device,
            dense: &graph.dense,
            registry: &mut graph.registry,
            weights: Weights(&graph.banks[layer]),
            layer,
            h: 2048,
            dtype: d,
            history: History {
                tokens: &tokens,
                cache: &slot,
                updates: &mut updates,
            },
            observer: Some(&mut tape),
            qsa_probe: false,
        };
        let (post, _) = b.decoder(
            qwen4::plan()[layer],
            input.clone(),
            (layer == 1).then_some(&batch),
        )?;
        for (c, raw) in updates {
            tape.state("cache", c, d, &raw)?;
        }
        if layer == 1 {
            let conv = tape
                .numbers
                .remove("1.ple.history")
                .context("no PLE convolution output")?;
            tape.numbers.insert("cache.1.conv1".into(), conv);
            let mut cursor = slot.progress().target;
            cursor.push(token, false)?;
            tape.indices.insert(
                "cache.1.conv2".into(),
                cursor.lookback.map(i64::from).into(),
            );
        } else {
            let weights = Weights(&graph.banks[graph.descriptor.block]);
            let mut head = Block {
                device: &device,
                dense: &graph.dense,
                registry: &mut graph.registry,
                weights,
                layer: graph.descriptor.block,
                h: 2048,
                dtype: d,
                history: (),
                observer: None,
                qsa_probe: false,
            };
            let (collapse, _) = mixer::read(&mut head, "output", &post)?;
            let mut ids = r.ids.clone();
            ids.sort_unstable();
            ids.dedup();
            let w = weights.get("output.weight")?;
            let mut logits = Vec::with_capacity(ids.len());
            for &id in &ids {
                let row = w.slice_view(u64::from(id) * 2048 * 2, 2048);
                logits.extend(graph.dense.product(&row, &collapse)?);
            }
            tape.numbers.insert("target.collapse".into(), collapse);
            tape.numbers.insert("target.selected_logits".into(), logits);
            tape.indices
                .insert("head.ids".into(), ids.into_iter().map(i64::from).collect());
        }
    }
    let y = [3, 3, 4, 4, 2, 1, 8, 9, 1];
    let spans: Vec<_> = (0..9)
        .map(|i| Token {
            id: r.ids[i],
            absolute: i as u32,
            rope: [i as u32, y[i], y[8 - i]],
            ..token
        })
        .collect();
    let x = graph.embeddings(spans.iter().map(|t| t.id))?;
    tape.probe = true;
    let mut updates = Updates::new();
    let mut b = Block {
        device: &device,
        dense: &graph.dense,
        registry: &mut graph.registry,
        weights: Weights(&graph.banks[3]),
        layer: 3,
        h: 2048,
        dtype: d,
        history: History {
            tokens: &spans,
            cache: &slot,
            updates: &mut updates,
        },
        observer: Some(&mut tape),
        qsa_probe: true,
    };
    let output = attention::apply(&mut b, &x)?;
    tape.indices
        .insert("qsa.positions".into(), coordinates(&spans));
    tape.numbers.insert("qsa.x".into(), x);
    tape.numbers.insert("qsa.output".into(), output);
    println!(
        "isolated layer roots={} slot={:?}",
        graph.weight_bytes(),
        slot.owned()
    );
    tape.save("real")
}
