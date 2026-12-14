# Qwen4 chat video v1 — ADR-069 V0

**Decision, not an enabled feature.** [ADR-069 V0](../adr/ADR-069-qwen4-support.md#v0-freeze-the-video-input-and-decoder-contract)
fixes the input for E2 (wire), V1 (visual preprocessing) and V2 (decoding,
positions and serving). The [public part schema and limits](adr069-qwen4-video-v1.json)
are versioned together as `hf2q.qwen4.video.v1`. No new endpoint, runtime
capability, projector qualification or change to other families is implied.

## Public adapter

On `POST /v1/chat/completions` only, unary and SSE use the same extension.
A `user` or `tool` message's `content` array may interleave text, supported
images and the following **hf2q-specific** object. This is not an OpenAI video
part. `data` below denotes the complete base64 string, not a URL.

```text
{"type":"hf2q_video_v1","media_type":"video/mp4","data":BASE64_OF_MP4}
```

* All three fields are required, case sensitive, exactly once, no others. Reject
  duplicates before JSON object coalescing. Nonempty canonical RFC 4648 standard
  alphabet, required padding when applicable, zero unused bits, no whitespace,
  prefixes, data URLs, external URLs, paths, uploads, frame lists or references.
  Enforce decoded length from quartet and padding counts before allocating;
  schema `contentEncoding` alone does not validate this. Reject `video`,
  `video_url`, `input_video`, unknown versions and client timing, resize or
  sampling overrides. Never fetch media or interpret user text as controls.
* E2 must publish `capabilities.qwen4_video` on `GET /hf2q/v1/runtime` as
  `{enabled, reason, part_schema}` with the linked schema **including**
  `x-hf2q` and effective model/profile availability. `enabled` requires a
  qualified V2 decoder, exact Qwen4 profile and paired projector; otherwise
  false with the withholding reason. Generic vision support is insufficient.
  This contract describes that handoff, not an assertion about today's server.
* Fail the entire request before SSE headers or admission to generation. Use
  OpenAI error objects with `error.param=messages[i].content[j]` where known,
  `invalid_request_error` and codes `invalid_video` (400, syntax, damage or
  decode failure), `unsupported_video` (400, role, version, format or unavailable
  route), `video_timing` (400, missing/inconsistent metadata or VFR),
  `video_limit` (413, media limits), `context_length_exceeded` (400, expanded
  context). The router's whole-body 413 wins first. Transient pool/resource
  exhaustion is 503 `video_capacity`, not malformed input. No media bytes in
  errors, history echoes, logs or cache diagnostics.

## Decoder and rights

Use **in-process macOS AVFoundation** (`AVURLAsset`, `AVAssetReader`,
`AVAssetReaderTrackOutput`, CoreMedia/CoreVideo) from owned Rust serving code.
A linked native bridge may expose these public APIs, not a child process. No
Python, FFmpeg, Swift executable, peer, vendor service or alternative decoder
in production. The [Swift probe](../../scripts/adr069_video_probe.swift) is a
developer experiment, not that bridge. This avoids distributing a codec or
adding a third-party runtime. Unsupported hosts fail closed.

* Apple frameworks are proprietary system software, not Apache/MIT code.
  Reviewed [Xcode and Apple SDKs Agreement](https://www.apple.com/legal/sla/docs/xcode.pdf)
  EA2002 (06/08/2026), Xcode 27.2 `Contents/Resources/en.lproj/License.rtf`
  SHA-256 `38fd1750b4806544d8b8591aa9eef489c50b559272b8127e68c3fa483641559d`.
  §2.2.A(i–ii) covers development/testing on controlled Apple-branded machines;
  the general application-distribution restriction there excludes the macOS SDK.
  §§2.4, 2.7 still govern App Store distribution and restrictions on Apple
  software. Link the installed frameworks; do not copy SDKs, redistribute
  binaries from them, sublicense them or expose an SDK service.
* [macOS 27 SLA](https://www.apple.com/legal/sla/docs/macOS27.pdf) EA2005
  (07/11/2026), SHA-256 `c84027cb409c27847a2d19ad4d29887b957d4d3bd1abfebb5f3871238a5f8eeb`,
  §14.D expressly limits included AVC rights to personal, non-commercial consumer
  use with qualifying consumer-encoded or licensed-provider video. **Commercial
  use requires additional licensing.** Do not represent framework availability
  or the repository license as an AVC patent grant. Restrict use to authorized
  deployments and media; operators must obtain any additional rights and review
  their applicable installed terms. Surface this constraint alongside the part
  in E2/V2 operator documentation.
* The [checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)
  and [Transformers source](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py)
  are Apache-2.0 references, not decoder licenses. B1's [payload receipt](adr069-target-payload-receipt.json)
  and [source lock](adr069-070-reference-sources.json) bind the exact bytes.
  The replay uses these references only during development; it distributes
  neither reference implementations nor model data.

## Preflight before decoding any pixels

1. Check cancellation/deadline, model, projector, role and schema, all lengths,
   clip count and aggregate compressed bytes. Keep the [8 MiB HTTP limit](../../src/serve/api/router.rs)
   including JSON, base64, images, text and tools. Reserve ingress, parser and
   local storage before use. Decode base64 once with bounded writes into
   request-private storage (exclusive regular files, private directory, 0600,
   no symlinks or caller-supplied paths, immutable during both passes). Hash
   original container bytes. No sidecars or external data. For `AVURLAsset`
   request precise timing, forbid **all** reference resolution, disable aliases.
2. Accept self-contained, unfragmented MP4 only (`ftyp` major `isom`, `mp41`
   or `mp42`), exactly one enabled video track, one sample description. Reject
   external references, playlists, encryption, extra tracks **including audio**,
   edits, composition offsets/reordering, rotation/mirroring, non-square pixels,
   apertures changing the displayed raster and format changes. Require `avc1`
   H.264 Baseline, Main or High through level 4.1, progressive 8-bit 4:2:0,
   limited-range BT.709 primaries, matrix and transfer; no HDR or guessing
   absent/conflicting color metadata. Check dimensions from track, description
   and codec parameters, not a filename or MIME label. Bound both coded and
   displayed geometry; charge the larger raster. Bounds-check sizes, offsets,
   counts and sample ranges against file length before expansion. Abort on
   overflow, truncation, unsupported structures or inconsistent declarations.
3. Require a positive integer media timescale and exact track range starting at
   zero. Use sample tables and a compressed reader (`outputSettings=nil`), not
   estimated duration or frame grabs. Count all data samples, including those
   later discarded. Ignore only zero-sample framework markers, bounding reader
   iterations to `2*N+16` per pass. Require matching counts and one image per
   data sample. Let `d` be the positive first sample duration in track ticks,
   `s` the timescale. Every duration, including the last, must equal `d`,
   presentation time `i*d` for zero-based sample `i`, track duration `N*d`.
   Reject gaps, duplicate/reversed timestamps, edits and **VFR**, even if the
   average rate matches a supported CFR. Use checked rational arithmetic for
   these comparisons; no sort, interpolation or tolerance window.
4. Require a finite positive nominal track FPS equal to `s/d` rounded to
   binary32 (the framework field). Missing/zero FPS or missing source timing is
   a refusal even if another field looks plausible. Use the rational `s/d`, not
   the rounded nominal field or target sampling FPS, to obtain binary64 source
   FPS `f`. Do **not** adopt the 24 fps fallback at Transformers lines 171–176
   or [checkpoint processor lines 180–186](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/processing_qwen4.py#L180).
   VFR and irregular PTS cannot be represented by its `index / fps` clock.
5. Derive exact selection, grids, expanded token IDs and budgets for **all**
   clips. Admit once, then decode sequentially into `32BGRA`, stride-aware,
   top-left origin, discard alpha and reorder to RGB8 without further color
   adjustment. Recheck geometry, each decoded PTS against the compressed plan,
   data count, final reader completion and any reported decoded durations.
   The Apple pixel buffer may lack its own duration; only the already verified
   source duration at that exact PTS supplies it. Never substitute for missing
   source timing. Keep only selected frames, resizing as they arrive.

Check the root/request cancellation and deadline before every pass, allocation,
I/O chunk, sample read, resize, GPU submission and commit. Disconnect, shutdown,
timeout or refusal stops new work, cancels asset loads/readers (including blocked
reads), drains submitted work, joins the worker, drops buffers, removes private
files and releases reservations before reuse. No partial stream, token/cache
publication, retained history or cross-slot effects. Do not send a response to
a disconnected peer. V2 must prove cancellation and recovery through HTTP.

## Exact processing and charges

`Qwen3VLVideoProcessor.sample_frames` (lines 138–183) at the linked pin sets
`k=min(N,768,max(4,int(N/f*2)))` in that binary64 operation order. Use
`numpy.linspace(0,N-1,k).round().astype(int)` semantics: multiply index by the
binary64 step, force the final endpoint, round nearest ties to even. Do not
round half up, choose a fixed stride, or force four for clips shorter than four.
Reject `N<2` before `smart_resize`. Repeat the final **selected** frame and
index once when odd; `T=ceil(k/2)`. For pair `(i,j)`, use `(i/f+j/f)/2`,
formatted exactly as Python `<{time:.1f} seconds>` (locale independent).

Use `video_preprocessor_config.json` and the pinned `smart_resize`, `resize`
and `patchify`, not a future library default: bicubic RGB, factor 32, temporal
factor 2, **aggregate** area bounds 4,096 and 25,165,824, no optional per-frame
cap. Round each side to a multiple of 32 (nearest even); if padded aggregate
area exceeds the upper bound scale original sides by the square root of the
bound/original padded area and floor to multiples of 32 (at least 32); below
minimum use the lower bound and ceil. Rescale by 1/255, mean/std 0.5 per
channel. For resized `H,W`, grid `[T,H/16,W/16]`, patch layout and positions
follow the [graph contract §6](adr069-qwen4-graph-contract.md#6-visionvideo-preprocess-and-position-contracts).

Map each extension to one internal video at its original part position. Use the
same normalized message/tool-result order for harvesting and encoding. The
[encoder lines 688–709](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py#L688)
emit `[248053,248057,248054]`. Per checkpoint `processing_qwen4.py` lines
171–217 and 591–617, replace **only** that single pad, retaining the outer
controls. Insert for each pair the timestamp text, `248053`, `H*W/1024` copies
of `248057`, then `248054`. Count the actual trusted-segment BPE IDs for the
timestamps. No re-tokenization of user strings. Preserve original expanded IDs
for PLE separately from projected embeddings. Split temporal position segments,
carry multimodal types and RoPE deltas. Bind cache identity to ordered original
byte digests, policy, decoder/OS color path, exact rate/times, selected indices,
RGB identity, grid/positions, tokenizer and projector/model profile. Same grid
alone never permits reuse.

All limits are inclusive. Use checked sums/products across the entire request,
including repeats and history, before processing; never trim to fit.

| Scope | Limit |
|---|---|
| Clip | 4 MiB binary, 2 or more frames, at most 60 fps; even sides 32–1,920 and at most 2,073,600 pixels/frame |
| Request input | 2 clips, 5 MiB binary total, 60 s total (`sum N*d/s`), 1,800 decoded frames, 300,000,000 decoded source pixels (`sum N*h*w`) |
| Request processor | 122 padded sampled frames, `P=sum 2*T*H*W` ≤ 25,165,824 resized pixels, `V=P/2048` ≤ 12,288 video pads |
| Context | For each video charge its pads **plus** `2+2*T` controls and actual timestamp IDs in place of the original three IDs. Add all text, tool, image, other template, generation and reserved/slack positions; enforce the loaded envelope, not nominal model context. No exposing internal pads as client content. |

For body bytes `B`, binary bytes `C`, source frame count `N_total`, clips `K`,
reserve the following video staging allowance in bytes, maximum **640 MiB**:

```text
2*B + 2*C + 262144 + 64*(N_total+K)
+ max_clips(h * (2*align_up(4*w,256) + 3*w))
+ 15*P + 8192*V
```

This charges body and parsed strings, binary and file backing (also reserve `C`
on disk), metadata and timing, two aligned BGRA surfaces and one RGB frame
(serial clips), resized RGB plus F32 patches, and 2,048-wide F32 projections.
Charge larger actual strides/allocations rather than assuming alignment fits.
This is **not** a total RSS estimate. Reserve separately under L2 for decoder
private/reference surfaces, resize and vision scratch, token storage, images,
model, KV, pending transactions and concurrent slots. Charge each allocation
once, including existing ingress reservations. No measured bound for the
host/codec/profile or insufficient headroom means no admission. V1/V2 must
measure these terms; the probe is not a working-set qualification.

## Developer replay

From repository root on Apple Silicon with Xcode, Python and NumPy, set
`CHECKPOINT` to the B1-verified **revision directory**. Only five small source,
license and config files are read; no weights are loaded. `--fetch` retrieves
only the missing hash-locked Transformers processor. The second pass is offline.

```sh
proof=$(mktemp -d)
python3 -B scripts/test_adr069_video_contract.py --checkpoint "$CHECKPOINT" \
  --sources "$proof/sources" --fetch --output "$proof/a"
python3 -B scripts/test_adr069_video_contract.py --checkpoint "$CHECKPOINT" \
  --sources "$proof/sources" --output "$proof/b"
cmp "$proof/a/review.json" "$proof/b/review.json"
```

[The replay](../../scripts/test_adr069_video_contract.py) verifies the B2-bound
B1 locks before compiling only the pinned sampling, resize and timestamp/expansion
functions. Independent literal expectations cover short and odd clips, 30000/1001,
9→10 frames at 4 fps (`[0,3,5,8]` → `[0,2,4,7,9]`), the source-only 768 clamp,
limits, malformed parts and timing refusals. [The independent fixture builder](../../scripts/adr069_video_samples.py)
constructs tiny MP4s from original color vectors and hand-specified sample tables,
not an Apple writer. FFmpeg 8.1 was used only to derive the frozen AVC vectors
and independent post-compression RGB controls; no replay or product dependency.

On macOS 27.3 (26C60), Xcode 27.2 (27B52), Python 3.13.12, NumPy 2.3.5:

* Six 64×64 frames at 2 fps select all six; the same colors at 4 fps select
  `[0,2,3,5]`. Three at 2 fps repeat index 2. Decoded PTS matched exactly;
  decoded buffer durations were absent, compressed durations were exact. Center
  RGB differed from independent RGB24 by at most one code value (fixture
  tolerance two). This checks channel order/identity, not full V1 pixel parity.
* Alternating 100/200 ticks at 600 Hz reported nominal **4 fps** but failed
  before pixel decode. Zero-duration timing, truncated header, QuickTime brand
  and a contradictory JPEG sample declaration also failed before pixel decode.
  Cancellation before the pixel pass started no decode; after two frames
  `cancelReading` reached `.cancelled`. Probe limits (six frames, less than
  4 KiB each) are fixture guards, not v1 limits.
* The 24 × 1024² accounting vector hits exactly 12,288 pads and 489,967,168
  staging bytes at an 8,192-byte synthetic body and 1,024 binary bytes. It is
  a metadata calculation, not an encoded large clip. Reports contain per-file
  hashes, source identities, observations and plans. Independent replay on the
  same stack compares the complete receipts, not just a pass banner.
