//! G3 consumes original serving partitions and successful native ancestry.
//! This serial native consumer does not reproduce a fused cohort kernel.
use super::*;
use crate::{
    cli::{Cli, Command},
    inference::models::inkling2_loop::forward::admission,
    serve::api::inkling::PanelRequest,
};
use clap::Parser;
use mlx_native::gguf::GgufFile;
use std::{task::Poll, time::Duration};

mod input;
use input::{ids, number, Capture, Request};

struct Prepared {
    prompt: Vec<u32>,
    generated: Vec<u32>,
    wire: Vec<u8>,
    semantic: Value,
}

/// A point owns no model state and no copied recipe. Its parent is an earlier
/// successful native point; all token storage belongs to the captured request.
struct Point {
    request: usize,
    cursor: usize,
    commit: bool,
    parent: Option<PrefixRecipe>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct PrefixRecipe {
    point: usize,
    trim_one: bool,
}

fn canonical<'a>(point: &Point, prepared: &'a [Prepared]) -> impl Iterator<Item = u32> + 'a {
    let request = &prepared[point.request];
    request
        .prompt
        .iter()
        .chain(request.generated.iter())
        .take(point.cursor)
        .copied()
}

#[derive(Default)]
struct Ancestry {
    commit: Option<usize>,
    anchor: Option<usize>,
}

fn resolve(
    request: &Request,
    prompt: &[u32],
    points: &[Point],
    prepared: &[Prepared],
    requests: &[Request],
    ancestry: &[Ancestry],
) -> Result<Option<PrefixRecipe>> {
    let cached = request.cached_tokens;
    if cached == 0 {
        ensure!(
            request.recovery["source"] == "cold",
            "zero cursor has non-cold provenance"
        );
        return Ok(None);
    }
    let source = request.recovery["source"]
        .as_str()
        .context("missing recovery source")?;
    let mut candidates = Vec::new();
    for (index, point) in points.iter().enumerate() {
        if point.cursor != cached && point.cursor != cached + 1 {
            continue;
        }
        if !canonical(point, prepared)
            .take(cached)
            .eq(prompt[..cached].iter().copied())
        {
            continue;
        }
        let lane = requests[point.request].slot == request.slot;
        let native_ancestor = match source {
            "live" | "predecessor" => ancestry[request.slot].commit,
            "ancestor" => ancestry[request.slot].anchor,
            "disk" => None,
            _ => anyhow::bail!("positive cache lacks a reusable native source"),
        };
        if source != "disk" && native_ancestor != Some(index) {
            continue;
        }
        // Live/predecessor are native lane ancestry, not a coincidental other
        // conversation's equal IDs. Ancestor/disk may select a prompt image.
        if matches!(source, "live" | "predecessor" | "ancestor") && !lane {
            continue;
        }
        let preferred = match source {
            "live" | "predecessor" => point.commit,
            "ancestor" => !point.commit,
            "disk" => true,
            _ => anyhow::bail!("positive cache lacks a reusable native source"),
        };
        candidates.push((
            (lane, preferred, point.cursor == cached, point.request),
            PrefixRecipe {
                point: index,
                trim_one: point.cursor != cached,
            },
        ));
    }
    if source == "disk" && candidates.len() > 1 {
        let first = &points[candidates[0].1.point];
        ensure!(candidates.iter().all(|(_, candidate)| {
            let other = &points[candidate.point];
            first.request == other.request && first.cursor == other.cursor && first.parent == other.parent
        }), "multiple distinct native recipes match the disk prefix; archive ancestry is not established");
    }
    let (_, recipe) = candidates.into_iter().max_by_key(|(rank, _)| *rank)
        .context("no earlier successful prompt/commit point establishes this exact cached prefix (including at most one native predecessor row)")?;
    Ok(Some(recipe))
}

/// One original positive service extent is one physical tile. Passing a slice
/// to Target::prefill would instead run scalar rows and is deliberately absent.
fn tile(
    target: &mut Target<'_>,
    prompt: &[u32],
    [before, after]: [usize; 2],
) -> Result<Option<Row>> {
    ensure!(
        target.position() == before && before < after && after <= prompt.len(),
        "wrong original tile start/extent"
    );
    target.begin_prefill(&prompt[before..after], after == prompt.len())?;
    let row = loop {
        let slice = target.resume_row(usize::MAX, Instant::now() + Duration::from_secs(3600))?;
        match slice.result {
            Poll::Ready(row) => break row,
            Poll::Pending => ensure!(
                target.position() == before,
                "cooperative slice published a partial tile"
            ),
        }
    };
    ensure!(
        target.position() == after,
        "native tile width does not reproduce recorded physical extent"
    );
    ensure!(
        row.is_some() == (after == prompt.len()),
        "wrong original tile head boundary"
    );
    Ok(row)
}

fn suffix(target: &mut Target<'_>, request: &Request, prompt: &[u32]) -> Result<Row> {
    let mut head = None;
    for partition in &request.partitions {
        if let Some(row) = tile(target, prompt, *partition)? {
            head = Some(row);
        }
    }
    head.context("original suffix did not produce a prompt head")
}

fn compute(
    target: &mut Target<'_>,
    recipe: PrefixRecipe,
    points: &[Point],
    prepared: &[Prepared],
    requests: &[Request],
) -> Result<()> {
    // An explicit stack prevents long real conversations exhausting the host
    // stack. One graph edge per successful request, never expanded recipes.
    let mut chain = Vec::new();
    let mut next = Some(recipe);
    while let Some(recipe) = next {
        let point = points
            .get(recipe.point)
            .context("invalid recipe reference")?;
        if let Some(parent) = point.parent {
            ensure!(parent.point < recipe.point, "cyclic recipe");
        }
        chain.push(recipe);
        next = point.parent;
    }
    for recipe in chain.into_iter().rev() {
        let point = &points[recipe.point];
        let data = &prepared[point.request];
        suffix(target, &requests[point.request], &data.prompt)?;
        if point.commit {
            ensure!(
                (data.prompt.len()..=data.prompt.len() + data.generated.len() - 1)
                    .contains(&point.cursor),
                "commit contains unconsumed/terminal rows"
            );
            for token in &data.generated[..point.cursor - data.prompt.len()] {
                target.token(*token)?;
            }
        } else {
            ensure!(point.cursor == data.prompt.len(), "invalid prompt recipe");
        }
        ensure!(
            target.position() == point.cursor,
            "recipe ended at wrong canonical cursor"
        );
        if recipe.trim_one {
            // Recompute the entire original last tile/row first, not a shorter
            // tile that would silently change the numerical partition.
            target.trim(point.cursor - 1)?;
        }
    }
    Ok(())
}

fn prefix_witness(
    e: &mut Evidence,
    label: &str,
    target: &Target<'_>,
) -> Result<(Hash, Hash, Option<Hash>)> {
    let mut visits = Vec::with_capacity(48);
    target.state.check(&target.slots, target.cursor)?;
    let digest = if target.position() == 0 {
        ensure!(
            target.prefix_key() == target.state.origin
                && target.state.previous.is_none()
                && target.slots.iter().all(|slot| slot.cursor() == 0),
            "invalid reset native state"
        );
        // No visible history exists at zero. Reset intentionally does not
        // clear dead ring/journal storage, which is not a canonical plane.
        Sha256::new()
            .chain_update(target.state.origin)
            .chain_update(target.prefix_key())
            .chain_update(0usize.to_le_bytes())
            .finalize()
            .into()
    } else {
        state(target, |visit| visits.push(visit))?
    };
    let undo: Hash = if target.position() == 0 {
        Sha256::digest([]).into()
    } else {
        Sha256::digest(bytemuck::cast_slice::<u16, u8>(&target.state.undo)).into()
    };
    e.log(json!({"stage":"recorded-prefix","case":label,"cursor":target.position(),
        "state_sha256":hex::encode(digest),"undo_sha256":hex::encode(undo),
        "previous":target.state.previous.map(hex::encode),"visits":visits,"observed":target.observe()?}))?;
    Ok((digest, undo, target.state.previous))
}

fn outcome(value: &Value) -> Result<Value> {
    ensure!(
        value["error"].is_null() && matches!(value["finish"].as_str(), Some("stop" | "tool_calls")),
        "native parser/grammar did not complete successfully: {value}"
    );
    let calls = value["tool_calls"].as_array().context("missing native ordered tool calls")?.iter().map(|call| -> Result<Value> {
        ensure!(call["type"] == "function", "non-function native call");
        Ok(json!({"name":call["function"]["name"],
            "arguments":serde_json::from_str::<Value>(call["function"]["arguments"].as_str().context("missing native arguments")?)?}))
    }).collect::<Result<Vec<_>>>()?;
    // Only generated transport call IDs disappear. No text, argument, order,
    // reasoning or finish normalization participates in the comparison.
    Ok(
        json!({"text":value["text"],"reasoning":value["reasoning"],"finish":value["finish"],"calls":calls}),
    )
}

fn replay(
    e: &mut Evidence,
    capture: &Capture,
    control: &GreedyControl,
    context: usize,
    cold: &mut Target<'_>,
    warm: &mut [Target<'_>],
    owners: &mut [Recovery],
) -> Result<()> {
    let prepared = capture
        .requests
        .iter()
        .map(|request| -> Result<Prepared> {
            Ok(Prepared {
                prompt: ids(&capture.records[request.prompt_record]["ids"])?,
                generated: ids(&capture.records[request.terminal_record]["ids"])?,
                wire: capture.wire(request)?,
                semantic: capture.response(request)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut points = Vec::with_capacity(2 * prepared.len());
    let mut ancestry: Vec<Ancestry> = (0..capture.count).map(|_| Ancestry::default()).collect();
    let model = capture.plan["model"]
        .as_str()
        .context("missing validated request model")?;
    for (index, (request, data)) in capture.requests.iter().zip(&prepared).enumerate() {
        let label = format!("recorded-r{}-q{}", request.rank, request.index);
        let mut warm_decoder =
            PanelRequest::prepare_named(control, &data.wire, context, &data.prompt, model)?;
        let mut cold_decoder =
            PanelRequest::prepare_named(control, &data.wire, context, &data.prompt, model)?;
        ensure!(
            warm_decoder.images().len() == 0 && cold_decoder.images().len() == 0,
            "real OMP proof contains unsupported media provenance"
        );
        let (budget, max_tokens) = warm_decoder.recovery_limits();
        let parent = resolve(
            request,
            &data.prompt,
            &points,
            &prepared,
            &capture.requests,
            &ancestry,
        )
        .with_context(|| format!("resolve {label} source {}", request.recovery))?;
        e.log(json!({"stage":"recorded-request","case":label,"native_prompt_record":request.prompt_record,
            "native_terminal_record":request.terminal_record,"native_commit_record":request.commit_record,
            "native_service_records":request.service_records,"original":capture.summary["native_request_map"].as_array()
                .context("missing map")?.iter().find(|entry| entry["response_id"] == request.response_id),
            "joint":request.service_records.iter().filter_map(|i| {
                let joint = &capture.records[*i]["joint"];
                (!joint.is_null()).then(|| json!({"record":i,"joint":joint}))
            }).collect::<Vec<_>>(),
            "provenance":parent.map(|p| json!({"point":p.point,"trim_one":p.trim_one})),
            "consumer":"partition-matched serial native; not fused cohort kernel reproduction"}))?;
        let mut turn = owners[request.slot].resume(&mut warm[request.slot], None, &data.prompt)?;
        let preserved = turn.receipt().preserved;
        ensure!(
            serde_json::to_value(turn.receipt())? == request.recovery,
            "genuine recovery receipt differs from capture for {label}: {:?} versus {}",
            turn.receipt(),
            request.recovery
        );
        cold.reset()?;
        if let Some(parent) = parent {
            compute(cold, parent, &points, &prepared, &capture.requests)?;
        }
        ensure!(
            cold.position() == turn.cached(),
            "independent recipe cached cursor differs"
        );
        let cold_prefix = prefix_witness(e, &format!("{label}-cold-prefix"), cold)?;
        let warm_prefix = prefix_witness(e, &format!("{label}-warm-prefix"), turn.target)?;
        ensure!(
            cold_prefix == warm_prefix,
            "cached native state/undo differs for {label}"
        );
        let warm_head = suffix(turn.target, request, &data.prompt)?;
        let cold_head = suffix(cold, request, &data.prompt)?;
        let warm_observed = e.row(&format!("{label}-warm-head"), turn.target, &warm_head)?;
        let cold_observed = e.row(&format!("{label}-cold-head"), cold, &cold_head)?;
        ensure!(
            warm_observed == cold_observed,
            "exact native prompt state/head differs for {label}"
        );
        turn.retain(&data.prompt)?;
        if budget == 0 && max_tokens >= 8 {
            turn.retain_prompt_undo()?;
        }
        let warm_result = warm_decoder.decode(control, warm_head.logits, |token| {
            // The production sampler captures the ASSISTANT boundary before
            // consuming THINK, and preserves exactly the same bounded cue.
            if token == crate::core::inkling_encoding::THINK && budget == 0 {
                turn.retain_cue(max_tokens)?;
            }
            Ok(turn.token(token)?.logits)
        })?;
        let cold_result = cold_decoder.decode(control, cold_head.logits, |token| {
            Ok(cold.token(token)?.logits)
        })?;
        let warm_ids = ids(&warm_result["ids"])?;
        let cold_ids = ids(&cold_result["ids"])?;
        ensure!(
            warm_ids == data.generated
                && cold_ids == data.generated
                && warm_result["terminal"] == capture.records[request.terminal_record]["terminal"]
                && cold_result["terminal"] == warm_result["terminal"],
            "exact generated native IDs/terminal differ for {label}"
        );
        let warm_semantic = outcome(&warm_result)?;
        let cold_semantic = outcome(&cold_result)?;
        ensure!(
            warm_semantic == cold_semantic && warm_semantic == data.semantic,
            "exact content/reasoning/ordered tool arguments differ for {label}"
        );
        // Only request boundaries are hashed. No per-token head tapes or
        // repeated full-state host copies accompany ordinary generated rows.
        let warm_terminal = prefix_witness(e, &format!("{label}-warm-terminal"), turn.target)?;
        let cold_terminal = prefix_witness(e, &format!("{label}-cold-terminal"), cold)?;
        ensure!(
            warm_terminal == cold_terminal,
            "exact terminal native state differs for {label}"
        );
        let executed = turn.target.position();
        ensure!(
            executed == data.prompt.len() + request.decode_rows.len(),
            "generated physical row count differs"
        );
        let (target, owner) = turn.settle(Some(&warm_ids))?;
        let cursor = target.position();
        let retained = owner.retained_cursor(target);
        ensure!(
            cursor == number(&request.commit["cursor"])?
                && serde_json::to_value(retained)? == request.commit["retained_cursor"],
            "canonical successful settlement/retained cursor differs for {label}"
        );
        let fed = cursor
            .checked_sub(data.prompt.len())
            .context("commit before prompt")?;
        ensure!(fed < data.generated.len(), "commit includes terminal token");
        if cursor != executed {
            use crate::core::inkling_encoding::{ASSISTANT, END, THINK};
            ensure!(
                fed == 1 && data.generated.starts_with(&[ASSISTANT, THINK, END]) && budget == 0,
                "canonical commit lacks genuine empty-thought provenance"
            );
        }
        let prompt_point = points.len();
        points.push(Point {
            request: index,
            cursor: data.prompt.len(),
            commit: false,
            parent,
        });
        let commit_point = points.len();
        points.push(Point {
            request: index,
            cursor,
            commit: true,
            parent,
        });
        ancestry[request.slot].commit = Some(commit_point);
        if !preserved {
            ancestry[request.slot].anchor = Some(prompt_point);
        }
        e.log(json!({"stage":"recorded-settled","case":label,"prompt_point":prompt_point,"commit_point":commit_point,
            "executed_cursor":executed,"canonical_cursor":cursor,"canonical_consumed_generated_rows":fed,
            "retained_cursor":retained,"ids":warm_ids,"terminal":warm_result["terminal"],"semantic":warm_semantic,
            "native_decoder":warm_result,"exact":true,"observed":target.observe()?}))?;
    }
    Ok(())
}

fn run_inner(e: &mut Evidence, directory: &Path) -> Result<()> {
    let capture = Capture::load(directory)?;
    let args = capture.plan["server_args"]
        .as_array()
        .context("missing serving argv")?
        .iter()
        .map(|v| v.as_str().context("invalid serving argument"))
        .collect::<Result<Vec<_>>>()?;
    let cli = Cli::try_parse_from(std::iter::once("hf2q").chain(args))?;
    let Command::Serve(args) = cli.command else {
        anyhow::bail!("recorded public proof requires ordinary serve");
    };
    let context = number(&capture.plan["server_settings"]["context"])?;
    ensure!(
        args.planning.ctx.map(|n| n as usize) == Some(context)
            && number(&capture.plan["server_settings"]["slots"])? == capture.count
            && args
                .planning
                .max_slots
                .is_none_or(|n| n as usize == capture.count)
            && (capture.count == 1 || args.planning.max_slots.is_some()),
        "recording must freeze actual explicit context and cohort slots"
    );
    ensure!(
        args.tokenizer.is_none(),
        "public G3 must use the artifact's actual tokenizer, not an H override"
    );
    let model = args
        .model
        .as_deref()
        .or_else(|| args.target.as_deref().map(Path::new))
        .context("missing frozen public model path")?;
    let artifacts = capture.plan["artifacts"]
        .as_array()
        .context("missing artifact identities")?;
    for role in ["weights", "tokenizer", "template"] {
        ensure!(
            artifacts
                .iter()
                .any(|a| a["role"] == role && a["path"].as_str().map(Path::new) == Some(model)),
            "public artifact must bind its embedded {role} identity"
        );
    }
    let file = GgufFile::open(model)?;
    let request_model = capture.plan["model"]
        .as_str()
        .context("missing frozen model alias")?;
    ensure!(
        request_model == REPO
            || request_model == "Inkling-2-Mini"
            || file.metadata_string("general.name") == Some(request_model)
            || model.to_str() == Some(request_model)
            || model.file_name().and_then(|n| n.to_str()) == Some(request_model)
            || model.file_stem().and_then(|n| n.to_str()) == Some(request_model),
        "frozen request model is not an exact public artifact alias"
    );
    let projector_path = artifacts
        .iter()
        .find(|a| matches!(a["role"].as_str(), Some("projector" | "mmproj")))
        .map(|a| a["path"].as_str().context("missing frozen projector path"))
        .transpose()?
        .map(Path::new);
    ensure!(
        args.mmproj
            .as_deref()
            .is_none_or(|path| Some(path) == projector_path),
        "explicit projector lacks frozen artifact identity"
    );
    let projector = projector_path.map(GgufFile::open).transpose()?;
    let tokenizer = InklingTokenizer::from_gguf(&file)?;
    let tokenizer_identity = tokenizer.semantic_identity().to_owned();
    let control = GreedyControl::new(tokenizer)?;
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let parse_budget = |value: Option<&str>| -> Result<Option<u64>> {
        value
            .map(crate::serve::operator_settings::parse_byte_size)
            .transpose()
            .map(|n| n.filter(|n| *n > 0))
            .map_err(anyhow::Error::msg)
    };
    let preflight = admission::PublicPreflight::new(
        &device,
        &file,
        admission::PublicRequest {
            capacity: context,
            context_explicit: true,
            slots: capture.count + 1,
            slots_explicit: true,
            queue: args.queue_capacity,
            kv_ceiling: parse_budget(args.planning.kv_cache_budget.as_deref())?,
        },
    )?;
    let weight_identity = preflight.weight_identity()?;
    let glp = args
        .glp
        .as_deref()
        .map(|reference| -> Result<_> {
            ensure!(
                reference.is_file()
                    && artifacts
                        .iter()
                        .any(|a| a["path"].as_str().map(Path::new) == Some(reference)),
                "GLP reference lacks frozen artifact bytes"
            );
            crate::inference::glp::discovery::load_inkling_glp(
                reference,
                args.glp_alpha,
                &file,
                Some(&weight_identity),
            )
        })
        .transpose()?;
    ensure!(
        args.glp.is_some() || args.glp_alpha.is_none(),
        "GLP dose without actual modifier"
    );
    if let Some(glp) = &glp {
        ensure!(
            glp.alpha() != 0.,
            "recorded GLP case requires a genuinely applied nonzero dose"
        );
    }
    let glp_identity = glp.as_ref().map(|p| {
        json!({"cache_identity":hex::encode(p.cache_identity()),"alpha":p.alpha(),
        "hook":p.vector().hook_point.as_str()})
    });
    let (mut warm, tower, geometry) = Target::load_public_serving(
        &worker,
        model,
        preflight,
        glp,
        projector.as_ref(),
        false,
        &weight_identity,
        &tokenizer_identity,
    )?;
    ensure!(
        tower.is_some() == projector.is_some()
            && geometry.capacity == context
            && geometry.slots == capture.count + 1,
        "public proof placement changed frozen geometry"
    );
    let mut cold = warm.pop().context("missing independent cold target")?;
    let pool = Rc::downgrade(&cold.state.pool);
    let mut owners = warm.iter().map(Recovery::new).collect::<Result<Vec<_>>>()?;
    let archive = if args.planning.kv_persist_path.is_some() {
        let quota = parse_budget(args.planning.kv_persist_budget.as_deref())?.unwrap_or(u64::MAX);
        // Never read a production cache image or operator key. This archive is
        // newly computed under the proof root, with the existing public key.
        let root = e.root.join("recorded-archive");
        fs::create_dir(&root)?;
        Some(Archive::open(&root, quota, TEST_KEY)?)
    } else {
        None
    };
    for owner in &mut owners {
        if let Some(archive) = &archive {
            owner.attach(archive.clone());
        }
    }
    e.log(json!({"stage":"recorded-placement","recording":capture.root,"plan_sha256":capture.summary["plan_sha256"],
        "input_files":capture.summary["files"],"source_commit":option_env!("HF2Q_BUILD_GIT_SHA"),
        "test_binary_sha256":file_hash(&env::current_exe()?)?,"serving_binary":capture.plan["binaries"][capture.summary["arm"].as_str().unwrap()],
        "model":model,"raw_model_sha256":artifacts.iter().find(|a| a["role"] == "weights" &&
            a["path"].as_str().map(Path::new) == Some(model)).context("missing model artifact")?["sha256"],"semantic_weight_identity":weight_identity,
        "tokenizer_identity":tokenizer_identity,"glp":glp_identity,"context":context,"warm_lanes":capture.count,"cold_lanes":1,
        "admission":cold.admission(),"observed":cold.observe()?,"archive":"independently computed proof-root archive, public TEST_KEY only",
        "claim":"exact partition/provenance matched serial native consumer",
        "not_claimed":"fused cohort kernel reproduction; actual four-client cold/warm ID/semantic parity and G5 remain separately required"}))?;
    let result = replay(
        e,
        &capture,
        &control,
        context,
        &mut cold,
        &mut warm,
        &mut owners,
    );
    // Release real owners and all lanes even on mismatch; preserve the evidence
    // and independently produced archive for inspection of failures.
    drop((owners, archive));
    let available = cold.state.pool.available.get();
    drop((cold, warm, tower));
    let released = pool.upgrade().is_none();
    let settled = crate::inference::device_settle::take_thread_unsettled().is_none();
    let ledger = crate::serve::resident_memory::process().total();
    e.log(json!({"stage":"recorded-released","checkpoint_grants_available":available,"expected_grants":capture.count+1,
        "pool_released":released,"queue_settled":settled,"ledger":ledger,"requests":capture.requests.len(),"success":result.is_ok()}))?;
    result?;
    ensure!(
        available == capture.count + 1 && released && settled && ledger == 0,
        "recorded G3 leaked checkpoint grants, placement, queue settlement or resident ledger"
    );
    Ok(())
}

pub(super) fn run(e: &mut Evidence, directory: &Path) -> Result<()> {
    let result = run_inner(e, directory);
    if let Err(error) = &result {
        e.log(json!({"stage":"recorded-failure","error":format!("{error:#}")}))?;
    }
    e.log.flush()?;
    result
}
