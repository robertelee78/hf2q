# Production Qwen cache allocation plans

This constructor-only extraction adds checked plans consumed by
`HybridKvCache::allocate_with_profile`, standalone TQ allocation and lazy
`ensure_la_capture`. It changes no native API/dependency, cache policy, context,
slots, speculation, kernel or teacher authentication profile. Source basis:
hf2q017ac49d5c608a86ef448f6695dbb5a39e680d70 / published mlx-native0.15.2.
The source-BF16 teacher remains an independent F32-cache profile with its own
limits; its estimator is not reused as a production plan.

Production alternatives remain U8 TQ codes plus F32 norms, or F32 K/V control.
There is no BF16 cache branch. TQ uses one byte per code and floor(D/256).max(1)
norms per position, independent of quantizer codebook bits. Full-attention roots
remain overwrite allocations, hidden beyond cursor; recurrent/conv roots remain
zeroed, both ping-pong legs allocated. Existing reset remains unchanged.

Initial planning checks products, byte/category sums, metadata cardinality,
conv-channel u32 and slot-rank conversions before Metal allocation. Allocation
traversal consumes descriptor dtype/shape/bytes/initialization, preserving layer
schedule, root order, labels and layer/MTP error contexts. At most one MTP slot is
added when requested; no arbitrary context/layer/metadata ceilings are added.
Zero capacity precedes zero sequence error. Empty schedules remain accepted.
Pure descriptor callbacks and actual Metal calls share the same traversal.

Capture tokens0 leaves existing activity untouched. Every positive request
invalidates activity before old-metadata collection/planning. Old metadata uses
checked shape products and the entire Metal backing extent, including views.
Reuse remains nseq1 existing_count>=request, otherwise exact-count only; nseq4
shrink can replace storage. Keep actions neither normalize nor clear retained
storage. Recurrent then conv allocations install immediately in slot order;
activity is published only after all succeed. Allocation failure preserves prior
successful replacements and leaves activity inactive. Base conv history remains
saturating_sub(1).max(1), capture history saturating_sub(1). Zero-byte capture conv
descriptors are represented until the native allocation fails after a successful
recurrent replacement; kernel1 base behavior is not changed.

Plans expose old backing extents plus new requested payload as a conservative
current-owner upper bound and count references without identity deduplication.
Retained-after is logical current storage, not reclamation credit. Old external,
raw, recorded, command or previously retired owners are outside this seam; wrapper
drop/completion/assignment does not prove physical release. No admission,
reservation enforcement, root lifetime closure or complete B/C/R/G bound is wired.

## Header-bound pure fixtures

The tests retain only scalar values from F1 GGUF headers. Serialized block count
includes nextn, which is subtracted before creating the base layer schedule.
Qwen3.8 artifact SHA cf0eb0103c1ffe7b3702670aa794a669bafbe328b95e892268305dd87c2c30d7:
65blocks/nextn1,16baseFA/48LA,KV4/D256,SSM group16/state128/inner6144,
conv4. Qwen3.6 artifact SHA815a22cab21649948352c0eea6e9be0d9d15606e2024d86e7bdb71fb9df08220:
41blocks/nextn1,10baseFA/30LA,KV2/D256,group16/state128/inner4096,conv4.
No tokenizer, payload, private path or model load is required.

At C262144/nseq4, including the single MTP slot:

| Requested payload | Qwen3.8 | Qwen3.6 |
| --- | ---: | ---: |
| TQ full attention | 37077647360B | 11995709440B |
| LA both legs | 1255145472B | 526909440B |
| Configured TQ total / roots | 38332792832B / 260 | 12522618880B / 164 |
| Fresh four-token capture / roots | 2510290944B / 96 | 1053818880B / 60 |
| F32 control total / roots | 147284033536B / 226 | 47771549696B / 142 |

Qwen3.8 four-to-five-token capture current-owner bound is base+old+new
43980947456B,452 reference upper count. Same four-token request adds zero roots;
nseq4 four-to-three replaces96 roots. These numbers are requested payload, not
physical fit or permission to allocate the full profile in a test.

## Demand-grown FA materialization (model qualification pending)

The allocation plan still describes a caller-selected physical extent. The
production constructor now separates the configured logical limit from that
extent: `max_seq_len` and all physical slots retain their original capacity;
FA roots initially hold `min(16384, max_seq_len)` rows. LA retains both full
ping-pong legs. MTP remains present even with speculation Off; TQ U8/F32-norm
and explicit F32-control representations are unchanged.

Before an actual append, restored spill/snapshot, or graft exceeds backing,
grow fourfold (16384 -> 65536 -> 262144 for the matched profile). Logical
admission, including the request's completion budget, still checks 262144;
physical kernel/view strides use the materialized row capacity. Joint prefill
and verifier windows materialize the maximum required extent once before their
layer loop. Normal decode within existing backing allocates/copies/drains
nothing for this mechanism and reads the canonical cursor, not every layer.

Growth first checks original hf2q-owned submitted commands and fences the actual
last target/MTP execution queue as well as the allocation queue. These can differ:
each `MlxDevice::new` creates a queue. Queue changes drain the previous producer
before its retained handle is replaced; steady-state calls only compare queue
identities. All replacement descriptors and containers precede allocation.
CPU copies walk every slot/head at its real old/new stride and preserve each
layer's initialized high water, including rows beyond a lowered current cursor.
Shallow restore/rollback cannot erase deeper retained/pending anchor rows.
Only after every replacement and copy succeeds are all roots and the physical
stride published. Cursors, LA state/parity, graft tags and slot lineage are not
changed by backing replacement. Dispatches bind KV roots afresh; the persistent
weight/prepared/decode scratch cache contains no KV-root binding to reuse.

Initialized extents are explicit per-layer/per-slot `initialized_len` high
waters, published by actual GPU writes and graft/snapshot/spill/fork copies.
The metadata-only `MultiSeqKvCache::append_for_seq` remains per-slot O(1) and
does not materialize or mark rows initialized. Its current consumers are fixture
cursor setup, not production target writes. Growth never promotes a cursor-only
advance into copied rows; fixtures that plant real bytes mark their initialized
extents explicitly. Rollback/reset/anchor cursor publication never lowers these
high waters or fabricates writes.

Persistence admission likewise uses logical context for both target and MTP
sequence bounds, while serialized tensors retain their actual compact shapes.
A fresh16K-backed cache must hydrate and restore a longer compatible checkpoint
without eager full-context allocation or a poisoned once-per-fingerprint lookup.
Successful completed tree-verifier layer writes publish their initialized high
water independently of EAGLE's current cursor. Root traversal during growth uses
a stack-backed iterator, not an allocated temporary vector.

The worker binds its existing aggregate KV grant (zero keeps existing unbounded
semantics). The cache conservatively charges the initial roots plus every
subsequent whole replacement attempt before allocation/copy, including abandoned
attempts, without any retirement/drop/command/view release credit. No GPU-copy
scratch is allocated: shared-storage copies use the existing roots directly.
External views may retain old allocations and remain covered by that monotonic
root charge. Anchor images, reclaimed-slot spills, execution/capture scratch and
test-owned observations still owe their separate existing quotas, live-RAM and
source-bound Q5/owned-RSS admission; the KV grant alone does not admit the process.
The pre-boot `initial_cache_payload_bytes` envelope deliberately remains the
full configured profile, so semantic snapshot/anchor readback bounds do not
silently shrink with materialization. `total_bytes` counts current F32 or TQ
roots plus LA/capture roots, not just F32 backing.

Qwen3.8 source-derived requested-byte arithmetic, not physical measurements:

| Materialization/ownership extent | Requested bytes |
| --- | ---: |
| Initial16384 FA rows plus unchanged LA | 3572498432 |
| Final65536-old +262144-new FA plus LA | 47602204672 |
| Initial + both growth attempts + LA, no release credit | 49919557632 |
| Unchanged aggregate48GiB KV grant | 51539607552 |

Twofold final growth would request56871616512B for old+new FA+LA alone,
exceeding that grant. Fourfold growth does not increase it; insufficient grants,
overflow, allocation/copy or producer failures fail before replacement-root
publication. Failed attempts remain charged. No promise that all separate
owners fit is inferred from the arithmetic.

The observed M7OWN request wave remains failed/spent: model load reached
serving, then the zero-compressor-growth guard stopped it at approximately6.5s
with +4161536B compressor growth, normal pressure and zero swap. Those samples
do not identify an individual allocator as the cause. The demand-backed subject
now compiles with locked release dependencies. Its frozen test image passed
33 focused tests (including all 11 new demand-backing regressions), with two
official-artifact continuation tests ignored. TQ/F32, all seven target/MTP routes,
tree high waters, persistence hydration, graft, anchors, spill and monotonic
allocation/grant failures are covered. The first run's foreign-device MTP fixture
failure remains retained; the fixture now uses production's `with_gpu_cache_mut`
context without weakening scratch ownership checks.

The current result is bound by
`c9b8ccb83c3cc59ab9200d421a47cf62fc57148a4a7df47ed932fb7112545d57`
and frozen image
`757821010faa4fbe0667ef3d175ae37987cfefdee028522d92c5b98b95d5a25e`.
No full model was loaded. Physical fit, realistic four-agent cold/resumed Off/K4,
full C2 and release qualification remain unproved. This does not restart or
refund the spent M7 scope or authorize its conditional MATCHED role.

```sh
cargo test --locked --bin hf2q demand_backing_ -- --nocapture
cargo test --locked --bin hf2q production_cache_plan_ -- --nocapture
```


## Historical allocation-plan validation (before demand backing)

Root validation passed ten focused pure tests with filter
`production_cache_plan_` (10 passed, none failed or ignored), locked all-target /
all-feature check (29.37s), and locked release build (38.96s). No Metal execution,
model, payload or full-context allocation was performed. The pure tests cover
actual scalar fixture totals and descriptor consumption, layout/initialization,
byte-code/norm floor, F32/no-MTP/single-MTP/empty schedule, allocation fault order
and context, capture reuse/shrink/mixed options/full backing extents, activity
failure/publication, zero conv partial-success, and checked overflow/errors.
Recorder/fault controls exercise allocation orchestration, not synthetic model
atomicity or native final-release behavior. Existing cache and teacher regressions
were not executed in this constructor-only slice; no full-context hardware
allocation is implied. View extent accounting is checked via injected metadata
and the production full-backing getter; no real Metal view was allocated. Host
reservation failure was not fault-injected.

```sh
cargo test --locked --bin hf2q production_cache_plan_ -- --nocapture
```

No speed, quality, physical residency, cap-fit, admission or full Q5 claim.
