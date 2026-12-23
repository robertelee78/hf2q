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
    let slot = cache_for(&source, &device, p, 9)?;
    let mut tape = Tape::default();
    let input = graph.embeddings([0, 1, 7, 9].map(|i| r.ids[i]).into_iter())?;
    let token = Token {
        id: r.ids[9],
        absolute: 0,
        rope: [7, 11, 13],
        valid: true,
        media: 0,
        segment: 0,
    };
    let tokens = [token];
    tape.indices
        .insert("positions".into(), coordinates(&tokens));
    let batch = table.gather(&slot, &tokens, &cancel, || Ok(()))?;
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
            let full = head.linear("output.weight", &collapse)?;
            let logits = ids.iter().map(|&id| full[id as usize]).collect();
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

// Poison a routing witness and every dependent output. The correction must
// recompute the suffix and preserve exactly one version of each plane.
#[test]
#[ignore = "requires verified B1 conversion, original B2 recipe and Metal"]
fn disputed_chain_replays_only_the_unpublished_suffix() -> Result<()> {
    let (r, _) = recipe()?;
    let source = Source::open(&env_path("HF2Q_QWEN4_FORWARD_OFFICIAL")?)?;
    let dev = MlxDevice::new()?;
    let mut graph = source.map(&dev, DType::BF16, 16 << 30, Some(&[0, 1, 2, 3, 4, 5, 6]))?;
    let cache = cache_for(&source, &dev, Precision::Bf16, 1)?;
    let ticket = cache.ticket();
    let tokens = [Token {
        id: r.ids[9],
        absolute: 0,
        rope: [7, 11, 13],
        valid: true,
        media: 0,
        segment: 0,
    }];
    let input = graph.embeddings([0, 1, 7, 9].map(|i| r.ids[i]).into_iter())?;
    let layers = &qwen4::plan()[0..7];
    let banks = &graph.banks[0..7];
    let output = Weights(&graph.banks[graph.descriptor.block]);
    let cancel = AtomicBool::new(false);
    let mut retained = Vec::new();
    let mut table = reader(&source, &dev, Precision::Bf16, 1, &cancel)?;
    let batch = table.gather(&cache, &tokens, &cancel, || Ok(()))?;
    let mut execute = |case: Option<usize>| -> Result<(Vec<f32>, Updates, Vec<u8>)> {
        let mut updates = Updates::new();
        let mut block = Block {
            device: &dev,
            dense: &graph.dense,
            registry: &mut graph.registry,
            weights: Weights(&banks[0]),
            layer: 0,
            h: 2048,
            dtype: DType::BF16,
            history: History {
                tokens: &tokens,
                cache: &cache,
                updates: &mut updates,
            },
            observer: None,
            qsa_probe: false,
        };
        let mut hidden = input.clone();
        let mut normalized = None;
        if let Some(index) = case {
            let mut injected = false;
            let mut staged = single::Staged::new(&mut retained);
            let mut classified = None;
            let mut early = Some(single::submit::start_zero(
                &mut block,
                layers[0],
                &hidden,
                layers.len(),
            )?);
            let completed = single::submit::chain(
                &mut block,
                banks,
                layers,
                hidden,
                &cancel,
                Some(&mut staged),
                batch.bf16_bits(),
                &mut normalized,
                &mut early,
                Some((output, &mut classified)),
                Some(&mut |states| {
                    // An earlier natural correction can invalidate the injected
                    // suffix before the disputed layer is reached. Re-inject it.
                    let first = layers.len() - states.len();
                    if index >= first {
                        injected = true;
                        single::submit::poison_route(states, index - first)?;
                    }
                    Ok(())
                }),
            );
            hidden = single::submit::join(early, completed)?;
            assert!(injected);
            if index + 1 == banks.len() {
                assert!(
                    classified.is_none(),
                    "unconfirmed last-layer classifier escaped"
                );
            } else {
                block.layer = graph.descriptor.block;
                block.weights = output;
                let (collapse, _) = mixer::read(&mut block, "output", &hidden)?;
                let expected = block.linear("output.weight", &collapse)?;
                let actual = floats(&classified.context("unpublished suffix did not reclassify")?)?;
                assert!(
                    actual == expected,
                    "classifier retained a stale suffix at {index}"
                );
            }
            for (layer, state) in staged.into_rows() {
                block.update_bytes(Component::Recurrent(*layer), bytes(state)?)?;
            }
        } else {
            for (i, &kind) in layers.iter().enumerate() {
                block.layer = i;
                block.weights = Weights(&banks[i]);
                if i == PLE_LAYER {
                    normalized = block.prepare_input(&mut hidden, Some(&batch))?;
                }
                hidden = single::run(&mut block, kind, hidden)?;
            }
        }
        Ok((
            hidden,
            updates,
            bytes(&normalized.context("missing PLE history")?)?.to_vec(),
        ))
    };
    let (expected, planes, history) = execute(None)?;
    for i in 0..layers.len() {
        let (actual, staged, replayed) = execute(Some(i))?;
        assert_eq!(actual, expected, "output after route dispute at {i}");
        assert_eq!(
            replayed, history,
            "wrong PLE history after route dispute at {i}"
        );
        assert_eq!(staged.len(), planes.len());
        for (left, a) in &planes {
            let (_, b) = staged
                .iter()
                .find(|(c, _)| c == left)
                .expect("missing staged plane");
            assert!(a == b, "changed {left:?} after route dispute at {i}");
        }
        assert_eq!(cache.ticket(), ticket);
    }
    Ok(())
}
