//! Extend B2's isolated real-width probes, not a substitute for a model panel.
//! The first decoder row and the nine independent attention rows have B2
//! counterparts. Later decoder rows and competitive attention are route controls.
use super::*;

const N: usize = 9;
const PREFIX: usize = 2045;
const D: DType = DType::BF16;

fn slot(source: &Source, device: &MlxDevice, delta: bool, capacity: usize) -> Result<Cache> {
    let mut identity = cache::tests::identity();
    identity.model_set = source.descriptor.model_set;
    identity.tokenizer = source.descriptor.token_map;
    let plan = cache::tests::isolated(&identity, delta)?;
    Cache::allocate(plan, capacity, Backend::Metal(device), 16 << 20)
}

fn payload(updates: &Updates, key: Component) -> Result<Payload<'_>> {
    let (_, raw) = updates
        .iter()
        .find(|(c, _)| *c == key)
        .context(Refusal::History)?;
    Ok(Payload::Host(raw))
}

fn decoder_window(
    graph: &mut Graph<'_>,
    table: &mut ple::Reader<'_>,
    cache: &mut Cache,
    tokens: &[Token],
    input: &[f32],
    tape: &mut Tape,
) -> Result<()> {
    let cancel = AtomicBool::new(false);
    let batch = table.gather(cache, tokens, &cancel, || Ok(()))?;
    let mut updates = Updates::new();
    let window = ReadWindow::new(cache);
    let mut b = Block {
        device: graph.dense.device,
        dense: &graph.dense,
        registry: &mut graph.registry,
        weights: Weights(&graph.banks[1]),
        layer: 1,
        h: 2048,
        dtype: D,
        history: History {
            tokens,
            cache: &window,
            updates: &mut updates,
        },
        observer: Some(tape),
        qsa_probe: false,
    };
    // B2 supplies the same four independent streams to both isolated blocks.
    let (_, norm) = b.decoder(Layer::DeltaNet, input.to_vec(), Some(&batch))?;
    b.layer = 3;
    b.weights = Weights(&graph.banks[3]);
    let (post, _) = b.decoder(Layer::Qsa, input.to_vec(), None)?;
    b.layer = graph.descriptor.block;
    b.weights = Weights(&graph.banks[b.layer]);
    let (collapse, _) = mixer::read(&mut b, "output", &post)?;
    let logits = b.linear("output.weight", &collapse)?;
    tape.numbers
        .entry("target.collapse".into())
        .or_default()
        .extend(collapse);
    tape.numbers
        .entry("logits".into())
        .or_default()
        .extend(logits);
    let cuts = [tokens.len()];
    batch
        .roll(cache, bytes(&norm.context(Refusal::History)?)?, &cuts)?
        .prepare(cache, &[], 4 << 20, tokens.len(), |_, req| {
            payload(&updates, req.plane.component)
        })?
        .publish();
    let prefix = format!("cache.{}", cache.progress().target.physical);
    for p in cache.plan().planes() {
        tape.state(&prefix, p.component, D, cache.read(p.component)?)?;
    }
    assert_eq!(
        tape.numbers
            .remove("1.ple.history")
            .context("missing PLE history")?,
        tape.numbers[&format!("{prefix}.1.conv1")]
    );
    tape.indices.insert(
        format!("{prefix}.1.conv2"),
        cache.progress().target.lookback.map(i64::from).into(),
    );
    Ok(())
}

fn attention_window(
    graph: &mut Graph<'_>,
    cache: &mut Cache,
    tokens: &[Token],
    pending_limit: usize,
    mut tape: Option<&mut Tape>,
) -> Result<()> {
    let x = graph.embeddings(tokens.iter().map(|t| t.id))?;
    let mut updates = Updates::new();
    let window = ReadWindow::new(cache);
    let mut block = Block {
        device: graph.dense.device,
        dense: &graph.dense,
        registry: &mut graph.registry,
        weights: Weights(&graph.banks[3]),
        layer: 3,
        h: 2048,
        dtype: D,
        history: History {
            tokens,
            cache: &window,
            updates: &mut updates,
        },
        observer: tape.as_deref_mut().map(|t| t as &mut dyn Observer),
        qsa_probe: false,
    };
    let output = attention::apply(&mut block, &x)?;
    let mut tx = cache.transaction(cache.ticket(), pending_limit)?;
    tx.stage(tokens, &[], |request| {
        payload(&updates, request.plane.component)
    })?;
    tx.prepare(tokens.len())?.publish();
    if let Some(t) = tape {
        t.floats(3, "x", &x);
        t.floats(3, "output", &output);
    }
    Ok(())
}

fn attention_run(
    graph: &mut Graph<'_>,
    mut cache: Cache,
    tokens: &[Token],
    chunks: &[usize],
    label: &str,
    tape: &mut Tape,
) -> Result<()> {
    let mut probe = Tape {
        probe: true,
        ..Tape::default()
    };
    let mut start = 0;
    for &size in chunks {
        attention_window(
            graph,
            &mut cache,
            &tokens[start..start + size],
            4 << 20,
            Some(&mut probe),
        )?;
        start += size;
    }
    assert_eq!(start, tokens.len());
    assert_eq!(cache.progress().target.physical, cache.capacity());
    probe
        .indices
        .insert("qsa.positions".into(), coordinates(tokens));
    for (name, values) in probe.numbers {
        tape.numbers.insert(name.replacen("qsa", label, 1), values);
    }
    for (name, values) in probe.indices {
        tape.indices.insert(name.replacen("qsa", label, 1), values);
    }
    for plane in cache.plan().planes() {
        tape.state(label, plane.component, D, cache.read(plane.component)?)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires verified B1 conversion, original B2 recipe and Metal"]
fn real_continuations() -> Result<()> {
    let (r, _) = recipe()?;
    let source = Source::open(&env_path("HF2Q_QWEN4_FORWARD_OFFICIAL")?)?;
    let device = MlxDevice::new()?;
    let mut graph = source.map(&device, D, 8 << 30, Some(&[1, 3]))?;
    let cancel = AtomicBool::new(false);
    let mut table = reader(&source, &device, Precision::Bf16, N, &cancel)?;
    let id = |i: usize| r.ids[i % r.ids.len()];
    let token = |i: usize| Token {
        id: id(i),
        absolute: i as u32,
        rope: [i as u32; 3],
        valid: true,
        segment: 0,
    };
    let input = graph.embeddings((0..N).flat_map(|i| [0, 1, 7, 9].map(|j| id(i + j))))?;
    let rows: Vec<_> = (0..N)
        .map(|i| Token {
            id: id(i + 9),
            rope: [7, 11, 13].map(|v| v + i as u32),
            ..token(i)
        })
        .collect();
    let y = [3, 3, 4, 4, 2, 1, 8, 9, 1];
    let axes: Vec<_> = (0..N)
        .map(|i| Token {
            rope: [i as u32, y[i], y[N - 1 - i]],
            ..token(i)
        })
        .collect();
    // Keep a real, unaligned prefix. Row 2052 must drop a complete group;
    // subsequent rows must append their open tail outside the top-512 budget.
    let long: Vec<_> = (0..PREFIX + N).map(token).collect();
    let mut seed = slot(&source, &device, false, long.len())?;
    for chunk in long[..PREFIX].chunks(128) {
        attention_window(&mut graph, &mut seed, chunk, 4 << 20, None)?;
    }
    for (name, chunks) in [
        ("serial", &[1; N][..]),
        ("split", &[3, 2, 4][..]),
        ("prefill", &[N][..]),
    ] {
        let mut tape = Tape::default();
        let mut cache = slot(&source, &device, true, N)?;
        let mut start = 0;
        for &size in chunks {
            let end = start + size;
            decoder_window(
                &mut graph,
                &mut table,
                &mut cache,
                &rows[start..end],
                &input[start * 8192..end * 8192],
                &mut tape,
            )?;
            start = end;
        }
        let committed = cache
            .positions(cache::Stream::Target)?
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(committed, rows);
        tape.indices
            .insert("positions".into(), coordinates(&committed));
        attention_run(
            &mut graph,
            slot(&source, &device, false, N)?,
            &axes,
            chunks,
            "qsa",
            &mut tape,
        )?;
        let mut resumed = slot(&source, &device, false, long.len())?;
        resumed.migrate_from(&seed)?;
        // Reject a different, full-length branch *after* attention has read
        // its new K/V rows. Retry in the same allocation, including one-row
        // cuts, so any exposure of the abandoned suffix reaches the tape.
        let ticket = resumed.ticket();
        let before = resumed.snapshot(16 << 20)?.key;
        let mut rejected = long[PREFIX..].to_vec();
        for (i, t) in rejected.iter_mut().enumerate() {
            t.id = id(PREFIX + i + 1);
        }
        assert_ne!(rejected, long[PREFIX..]);
        let failure = attention_window(&mut graph, &mut resumed, &rejected, 0, None).unwrap_err();
        assert!(
            failure.to_string().contains("pending payload"),
            "{failure:#}"
        );
        assert_eq!(resumed.ticket(), ticket);
        assert_eq!(resumed.snapshot(16 << 20)?.key, before);
        attention_run(
            &mut graph,
            resumed,
            &long[PREFIX..],
            chunks,
            "long",
            &mut tape,
        )?;
        tape.save(&format!("native.{name}"))?;
    }
    Ok(())
}
