"""Independent ISO BMFF fixture builder, not a decoder. No model or Apple APIs.

The six tiny IDR vectors are solid 64x64 planes (Y, Cb, Cr), in order:
(16,128,128), (63,102,240), (173,42,26), (32,240,118), (235,128,128), (126,128,128).
Recipe: concatenate each plane's constant byte repeated 4096/1024/1024 times;
feed that sequence to FFmpeg 8.1 with -f rawvideo -pixel_format yuv420p
-video_size 64x64 -framerate 4 -i pipe:0 -an -c:v libx264 -profile:v baseline
-level:v 3.1 -color_primaries bt709 -color_trc bt709 -colorspace bt709 -qp 12
-g 1 -threads 1 -x264-params stitchable=1 -f h264 pipe:1. Keep NAL types 7,
8 and 5 without Annex B start codes. At -framerate 2 only the SPS changes.
Frozen vectors avoid encoder, clock, metadata and muxer variation on replay.
"""
from struct import pack

SPS = {2: '6742c01fdc4269a810100a000003000200000300081e3067',
       4: '6742c01fdc4269a810100a000003000200000300101e3067'}
PPS = bytes.fromhex('68ce32c8')
FRAMES = tuple(bytes.fromhex(nal) for nal in (
    '658884046898a0002fbf2727275d75d75d75d75d75d780',
    '658882011a118a00029bf1c000439638000a3e49c9c9d75d75d75d75d75d75e0',
    '658884046846280009a64700013b78e00028432727275d75d75d75d75d75d780',
    '658882011a118a0002d9b1c00052aa38000821c9c9c9d75d75d75d75d75d75e0',
    '65888404684628000bc151c64e4e4ebaebaebaebaebaebaf',
    '658882011a118a000202b471939393aebaebaebaebaebaebc0',
))
# Independent post-compression center pixels (FFmpeg 8.1 -i fast.mp4 -pix_fmt
# rgb24 -f rawvideo -), not idealized pre-encode colors: AVC is lossy.
RGB = [(0, 0, 0), (231, 0, 0), (17, 254, 6), (1, 0, 241), (253, 255, 255), (125, 127, 127)]


def words(*values):
    return pack('>' + 'I' * len(values), *values)


def box(tag, *parts):
    body = b''.join(parts)
    return words(8 + len(body)) + tag + body


def movie(deltas, fps=4, brand=b'isom', codec=b'avc1'):
    """One self-contained chunk. Deltas in 1/600 s, in display order."""
    ftyp = box(b'ftyp', brand, words(0), brand)
    samples = [words(len(frame)) + frame for frame in FRAMES[:len(deltas)]]
    mdat = box(b'mdat', *samples)
    clock = words(0, 0, 600, sum(deltas))
    matrix = words(65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
    mvhd = box(b'mvhd', words(0), clock, words(65536, 1 << 24, 0, 0), matrix, bytes(24), words(2))
    tkhd = box(b'tkhd', words(3, 0, 0, 1, 0, sum(deltas)), bytes(16), matrix, words(64 << 16, 64 << 16))
    mdhd = box(b'mdhd', words(0), clock, words(0x55c40000))
    hdlr = box(b'hdlr', words(0, 0), b'vide', bytes(13))
    vmhd = box(b'vmhd', words(1, 0, 0))
    dinf = box(b'dinf', box(b'dref', words(0, 1), box(b'url ', words(1))))
    sps = bytes.fromhex(SPS[fps])
    avcc = box(b'avcC', b'\x01', sps[1:4], b'\xff\xe1', pack('>H', len(sps)), sps,
               pack('>BH', 1, len(PPS)), PPS)
    entry = box(codec, words(0, 1), bytes(16), pack('>HHIIIH', 64, 64, 72 << 16, 72 << 16, 0, 1),
                bytes(32), words(0x0018ffff), avcc, box(b'colr', b'nclx', pack('>HHHB', 1, 1, 1, 0)))
    stbl = box(b'stbl', box(b'stsd', words(0, 1), entry),
               box(b'stts', words(0, len(deltas)), *(words(1, d) for d in deltas)),
               box(b'stsc', words(0, 1, 1, len(samples), 1)),
               box(b'stsz', words(0, 0, len(samples), *map(len, samples))),
               box(b'stco', words(0, 1, len(ftyp) + 8)))
    mdia = box(b'mdia', mdhd, hdlr, box(b'minf', vmhd, dinf, stbl))
    return ftyp + mdat + box(b'moov', mvhd, box(b'trak', tkhd, mdia))
