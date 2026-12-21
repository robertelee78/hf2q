"""Produce the qualification observer from the pinned B2 tag, never the installed binary.

Run against a separate source checkout. Build with the same flags as the
unmodified control. HF2Q_SCORE_FILE is reserved for sequential, single-client
teacher capture, not timing, live traffic or concurrent callers.
"""
import argparse
import hashlib
from pathlib import Path

SOURCE = "052ef1ea9da2ab10b8a86b9f8781fc515e65349538bf07d31c91a09fbaef87d1"
OBSERVER = "a5ad0fe103d4f51ec3c0a8940b6c70d078f4a39e153fc2988dfdd9777e9c48ab"

# Original line, number of consumed lines, observer insertion. The digest
# below is the applicability test; don't apply these to a moving checkout.
EDITS = (
    (4991, 0, r"""// Qualification-only observer, single caller, append-only file owned by the harness.
// Never alter inputs, visibility, command dependencies, selectors or sampling.
const Hf2qCapture = struct {
    extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;
    extern "c" fn fwrite(src: *const anyopaque, width: usize, count: usize, file: *anyopaque) usize;
    extern "c" fn fclose(file: *anyopaque) c_int;

    fn enabled() bool {return std.c.getenv("HF2Q_SCORE_FILE") != null;}
    fn put(file: *anyopaque, data: anytype) !void {
        const bytes = std.mem.sliceAsBytes(data);
        if (bytes.len > 0 and fwrite(bytes.ptr, 1, bytes.len, file) != bytes.len) return error.ScoreWrite;
    }
    fn emit(kind: u32, at: usize, ids: []const u32, tail: usize, logits: ?A, vocab: usize) !void {
        const path = std.c.getenv("HF2Q_SCORE_FILE") orelse return;
        const file = fopen(path, "ab") orelse return error.ScoreOpen;
        defer if (fclose(file) != 0) @panic("failed closing teacher capture");
        const len = if (logits) |arr| mlx.mlx_array_size(arr) else 0;
        if (len % vocab != 0) return error.ScoreWidth;
        const header = [_]u32{0x31433747, kind, @intCast(at), @intCast(ids.len), @intCast(tail), @intCast(len/vocab), @intCast(vocab)};
        try put(file,header[0..]);
        try put(file,ids);
        if (logits) |arr| {
            if (mlx.mlx_array_dtype(arr) != .float32) return error.ScoreType;
            var a = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(a);
            try mlx.check(mlx.mlx_contiguous(&a, arr, false, mlx.gpuStream()));
            try mlx.check(mlx.mlx_array_eval(a));
            const p = mlx.mlx_array_data_float32(a) orelse return error.ScoreMissing;
            try put(file,p[0..len]);
        }
    }
};

"""),
    (5463, 1, r"""    const at = st.n;
    const tail = cedTail(m, st, switch(ids) { .host => |h| h.len, .gpu => 1 }, want) orelse 0;
    const result = try extendChunk(m, gpa, st, ids, want, vision);
    errdefer if (result.ctx != null) { _ = mlx.mlx_array_free(result); };
    if (Hf2qCapture.enabled()) {
        var token: [1]u32 = undefined;
        const input: []const u32 = switch(ids){ .host => |h| h, .gpu => |t| blk: { token[0] = try hostToken(t); break :blk &token; } };
        try Hf2qCapture.emit(@intFromEnum(want), at, input, tail, if (result.ctx == null) null else result, m.vocab);
    }
    return result;
"""),
    (7015, 0, r"""    if (Hf2qCapture.enabled()) try Hf2qCapture.emit(5,st.n,prompt,0,null,m.vocab);
"""),
    (7601, 1, r"""    const g = try draftGraph(&sc, m, st, t1, Hf2qCapture.enabled());
"""),
    (7619, 1, r"""    var d = try draftRead(&sc, m, gpa, a.t1, &a.ev, a.want_conf, false);
    errdefer d.deinit(gpa);
    if (Hf2qCapture.enabled()) try Hf2qCapture.emit(4,a.n,d.ids,0,a.ev[2],m.vocab);
    return d;
"""),
    (7632, 1, r"""    const g = try draftGraph(&sc, m, st, t1, keep_logits or Hf2qCapture.enabled());
"""),
    (7635, 1, r"""    var d = try draftRead(&sc, m, gpa, t1, &ev, g.want_conf, keep_logits);
    errdefer d.deinit(gpa);
    if (Hf2qCapture.enabled()) try Hf2qCapture.emit(4,st.n,d.ids,0,ev[2],m.vocab);
    return d;
"""),
)


def instrument(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("not the pinned B2 deepseek_v41.zig")
    lines = raw.splitlines(keepends=True)
    for start, count, replacement in reversed(EDITS):
        lines[start - 1:start - 1 + count] = [replacement.encode()]
    result = b"".join(lines)
    if hashlib.sha256(result).hexdigest() != OBSERVER:
        raise ValueError("observer source changed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    instrumented = instrument(args.source.read_bytes())
    with args.output.open("xb") as f:
        f.write(instrumented)


if __name__ == "__main__":
    main()
