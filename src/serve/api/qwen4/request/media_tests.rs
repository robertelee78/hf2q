use super::*;
use serde_json::json;

#[test]
fn part_errors_precede_key_coalescing_and_do_not_echo_media() {
    let cases = [
        (
            r#""type":"hf2q_video_v1","data":"AAAA","da\u0074a":"AAAA","media_type":"video/mp4""#,
            "invalid_video",
        ),
        (
            r#""type":"hf2q_video_v1","type":"text","data":"AAAA","media_type":"video/mp4""#,
            "invalid_video",
        ),
        (
            r#""type":"hf2q_video_v1","data":"AAAA","media_type":"video/mp4","fps":1"#,
            "invalid_video",
        ),
        (
            r#""type":"hf2q_video_v1","media_type":"video/mp4""#,
            "invalid_video",
        ),
        (
            r#""type":"hf2q_video_v2","data":"AAAA""#,
            "unsupported_video",
        ),
        (r#""type":"video_url","url":"AAAA""#, "unsupported_video"),
        (
            r#""type":"hf2q_video_v1","data":"AAAA","media_type":"video/webm""#,
            "unsupported_video",
        ),
    ];
    for (raw, code) in cases {
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"here"}},{{{raw}}}]}}]}}"#
        );
        let error = wire::scan(body.as_bytes()).err().unwrap();
        assert_eq!(error.status, 400);
        assert_eq!(error.error.code.as_deref(), Some(code));
        assert_eq!(error.error.param.as_deref(), Some("messages[0].content[1]"));
        assert!(!serde_json::to_string(&error).unwrap().contains("AAAA"));
    }
    let body=br#"{"messages":[{"role":"assistant","content":[{"type":"hf2q_video_v1","data":"AAAA","media_type":"video/mp4"}]}]}"#;
    assert_eq!(
        wire::scan(body).err().unwrap().error.code.as_deref(),
        Some("unsupported_video")
    );
}

#[test]
fn parity_before_projector_or_decode() {
    for (data, code) in [("Zh==", "invalid_video"), ("Zg==", "unsupported_video")] {
        let body=serde_json::to_vec(&json!({"messages":[{"role":"user","content":[{"type":"hf2q_video_v1","data":data,"media_type":"video/mp4"}]}]})).unwrap();
        let wire = wire::scan(&body).unwrap();
        let error = media::Plans::inspect(body.len(), wire.parts, None)
            .err()
            .unwrap();
        assert_eq!(error.error.code.as_deref(), Some(code));
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "HF2Q_QWEN4_SOURCE and HF2Q_QWEN4_WIRE_DIR: corrected ADR-069 B1 ledger"]
fn pinned_media_requests_match_every_expanded_id_and_coordinate() -> anyhow::Result<()> {
    use crate::core::qwen4_encoding::{Qwen4Tokenizer, Span};
    use sha2::{Digest, Sha256};
    use std::{fs, path::PathBuf};
    let root = PathBuf::from(std::env::var_os("HF2Q_QWEN4_WIRE_DIR").unwrap());
    let source = PathBuf::from(std::env::var_os("HF2Q_QWEN4_SOURCE").unwrap());
    let vocab = Vocabulary::new(Qwen4Tokenizer::load(&source)?)?;
    let cfg = ServerConfig::default();
    let plan = fs::read(root.join("plan.json"))?;
    let hash = |b: &[u8]| hex::encode(Sha256::digest(b));
    assert_eq!(
        hash(&plan),
        "99c5bd95c906cc499cf0e7420541db28c69d509434974358e9e43bad4abefbc4"
    );
    let plan: Value = serde_json::from_slice(&plan)?;
    let admission = media::Admission {
        staging_bytes: 640 << 20,
        video: true,
        cancelled: &|| false,
    };
    let prepare = |body: &[u8], context| {
        inspect(body, "qwen4", context, &cfg, &vocab, Some(&admission))?.finish(None, &|| false)
    };
    let mut order = Vec::new();
    for case in plan["requests"].as_array().unwrap() {
        let file = |key: &str| fs::read(root.join(case[key].as_str().unwrap()));
        let body = file("request")?;
        assert_eq!(hash(&body), case["sha256"]);
        let reference = file("token_xyz")?;
        assert_eq!(hash(&reference), case["ledger"]);
        assert_eq!(hash(&file("artifact")?), case["content"]);
        let req =
            prepare(&body, 2048).map_err(|e| anyhow::anyhow!("{}: {:?}", case["name"], e.error))?;
        let media = req.media;
        let [src] = media.sources.as_slice() else {
            panic!("expected one source")
        };
        assert_eq!(hex::encode(src.digest), case["content"]);
        let grid = src.pixels.grid();
        assert_eq!(
            json!([grid.temporal, grid.height, grid.width]),
            case["grid"]
        );
        assert_eq!(media.spans.len(), grid.temporal);
        assert_eq!(req.prompt.len() * 16, reference.len());
        for (i, (&id, expected)) in req
            .prompt
            .iter()
            .zip(reference.chunks_exact(16))
            .enumerate()
        {
            let [t, y, x] = Span::rope(&media.spans, i);
            let row = [id, t, y, x];
            for (v, bytes) in row.iter().zip(expected.chunks_exact(4)) {
                assert_eq!(v.to_le_bytes(), bytes, "{} row {i}: {row:?}", case["name"]);
            }
        }
        if let Some(samples) = case["ffmpeg_samples"].as_array() {
            assert_eq!(src.clock, Some((600, 20)));
            assert_eq!(src.pixels.frames().len(), samples.len());
            for (i, (sample, frame)) in samples.iter().zip(src.pixels.frames()).enumerate() {
                assert_eq!(frame.index, sample["index"].as_u64().unwrap() as usize);
                // The center of a 256x256 source starts the (8,8) patch of a 16x16 grid.
                for channel in 0..3 {
                    let index = ((i / 2 * 256 + 144) * 6 + channel * 2 + i % 2) * 256;
                    let value = (src.pixels.patches()[index] * 127.5 + 127.5).round() as i64;
                    assert!((value - sample["center"][channel].as_i64().unwrap()).abs() <= 2);
                }
            }
        } else {
            assert_eq!(src.clock, None);
        }
        eprintln!(
            "{} rows={} ledger={} content={} first_rgb={} last_rgb={}",
            case["name"],
            req.prompt.len(),
            case["ledger"],
            case["content"],
            src.pixels.frames()[0].decoded_sha256,
            src.pixels.frames().last().unwrap().decoded_sha256
        );
        let mut parsed: Value = serde_json::from_slice(&body)?;
        order.push((parsed["messages"][0]["content"][0].take(), src.digest));
    }
    let image = |index: usize, text: &str| -> anyhow::Result<_> {
        let body = serde_json::to_vec(
            &json!({"model":"qwen4","messages":[{"role":"user","content":[order[index].0,{"type":"text","text":text}]}]}),
        )?;
        let req = prepare(&body, 2048).map_err(|e| anyhow::anyhow!("{:?}", e.error))?;
        Ok(req.media.identity([1; 32])?.unwrap())
    };
    let a = image(0, "describe")?;
    let continuation = image(0, "describe in depth")?;
    let b = image(1, "describe")?;
    assert_eq!(a.grids, continuation.grids);
    assert_eq!(a.content, continuation.content);
    assert_eq!(a.frames, continuation.frames);
    assert_eq!(a.grids, b.grids);
    assert_ne!(a.content, b.content);
    assert_ne!(a.frames, b.frames);
    let video = fs::read(root.join("video-0-1.json"))?;
    assert_eq!(
        prepare(&video, 2047).err().unwrap().error.code.as_deref(),
        Some("context_length_exceeded")
    );
    let images = media::Admission {
        video: false,
        ..admission
    };
    let error = inspect(&video, "qwen4", 2048, &cfg, &vocab, Some(&images))
        .err()
        .unwrap();
    assert_eq!(error.error.code.as_deref(), Some("unsupported_video"));
    let limited = media::Admission {
        staging_bytes: 1024,
        video: true,
        cancelled: &|| false,
    };
    let error = inspect(&video, "qwen4", 2048, &cfg, &vocab, Some(&limited))
        .err()
        .unwrap();
    assert_eq!(error.status, 503);
    assert_eq!(error.error.code.as_deref(), Some("video_capacity"));
    let call =
        |id: &str| json!({"id":id,"type":"function","function":{"name":"look","arguments":"{}"}});
    let body = serde_json::to_vec(&json!({"model":"qwen4","messages":[
    {"role":"user","content":"Inspect these results"},
    {"role":"assistant","tool_calls":[call("a"),call("b")]},
    {"role":"tool","tool_call_id":"b","content":[order[1].0]},
    {"role":"tool","tool_call_id":"a","content":[order[8].0,{"type":"text","text":"then"},order[0].0]}
    ]}))?;
    let media = prepare(&body, 2048)
        .map_err(|e| anyhow::anyhow!("{:?}", e.error))?
        .media;
    assert_eq!(
        media.sources.iter().map(|s| s.digest).collect::<Vec<_>>(),
        [order[8].1, order[0].1, order[1].1]
    );
    assert_eq!(
        media.spans.iter().map(|s| s.source).collect::<Vec<_>>(),
        [0, 0, 0, 0, 1, 2]
    );
    for s in &media.spans {
        assert_eq!(s.rows.len(), 64);
        assert_eq!(s.pads.len(), 64);
    }
    Ok(())
}
