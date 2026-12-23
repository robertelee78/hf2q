// The caller has validated the container and SPS and owns the immutable file.
// Only this translation unit owns Apple objects. No block captures Rust storage.
#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#include <stdatomic.h>

// Keep the C ABI in sync with apple.rs. The clock and count are from stts.
typedef struct {
    uint32_t width, height, timescale, duration;
    size_t count, surfaceBytes;
} HFVideoSpec;

enum {
    Ready = 0, Pending = 1, Skip = 2, End = 3,
    Invalid = -1, Unsupported = -2, Timing = -3, Limit = -4, Capacity = -5,
};

static int failure(NSError *error) {
    if ([error.domain isEqualToString:AVFoundationErrorDomain]) {
        switch (error.code) {
            case AVErrorOutOfMemory:
            case AVErrorDiskFull:
            case AVErrorDecoderTemporarilyUnavailable:
                return Capacity;
            case AVErrorReferenceForbiddenByReferencePolicy:
            case AVErrorContentIsProtected:
            case AVErrorDecoderNotFound:
            case AVErrorOperationNotSupportedForAsset:
            case AVErrorUnsupportedOutputSettings:
            case AVErrorFormatUnsupported:
                return Unsupported;
        }
    }
    if ([error.domain isEqualToString:NSPOSIXErrorDomain] &&
        (error.code == ENOMEM || error.code == EMFILE || error.code == ENFILE || error.code == ENOSPC)) {
        return Capacity;
    }
    return Invalid;
}

// No conversion to seconds or rounding to a preferred timescale. Even the
// largest int64 * int32 cross product fits in a signed 128-bit integer.
static bool exact(CMTime t, uint64_t ticks, uint32_t scale) {
    return t.flags == kCMTimeFlags_Valid && t.epoch == 0 && t.timescale > 0 &&
           (__int128)t.value * scale == (__int128)ticks * t.timescale;
}

static bool raster(CMFormatDescriptionRef format, HFVideoSpec spec, FourCharCode codec) {
    if (!format || CMFormatDescriptionGetMediaType(format) != kCMMediaType_Video ||
        CMFormatDescriptionGetMediaSubType(format) != codec) return false;
    CMVideoDimensions size = CMVideoFormatDescriptionGetDimensions(format);
    CGRect full = CGRectMake(0, 0, spec.width, spec.height);
    return size.width == (int32_t)spec.width && size.height == (int32_t)spec.height &&
           CGRectEqualToRect(CMVideoFormatDescriptionGetCleanAperture(format, true), full) &&
           CGSizeEqualToSize(CMVideoFormatDescriptionGetPresentationDimensions(format, true, true), full.size);
}

static bool sourceFormat(CMFormatDescriptionRef format, HFVideoSpec spec) {
    if (!raster(format, spec, kCMVideoCodecType_H264)) return false;
    NSDictionary *ext = (__bridge NSDictionary *)CMFormatDescriptionGetExtensions(format);
    NSNumber *fields = ext[(__bridge NSString *)kCMFormatDescriptionExtension_FieldCount];
    NSNumber *full = ext[(__bridge NSString *)kCMFormatDescriptionExtension_FullRangeVideo];
    // CoreMedia omits FullRangeVideo for video range. The source declaration
    // was already checked by the bitstream/container parser before this pass.
    return (!fields || [fields isEqual:@1]) && (!full || [full isEqual:@NO]) &&
           [ext[(__bridge NSString *)kCMFormatDescriptionExtension_ColorPrimaries]
               isEqual:(__bridge NSString *)kCMFormatDescriptionColorPrimaries_ITU_R_709_2] &&
           [ext[(__bridge NSString *)kCMFormatDescriptionExtension_TransferFunction]
               isEqual:(__bridge NSString *)kCMFormatDescriptionTransferFunction_ITU_R_709_2] &&
           [ext[(__bridge NSString *)kCMFormatDescriptionExtension_YCbCrMatrix]
               isEqual:(__bridge NSString *)kCMFormatDescriptionYCbCrMatrix_ITU_R_709_2];
}

@interface HFQwenVideoReader : NSObject {
@public
    HFVideoSpec spec;
    bool decode;
    AVURLAsset *asset;
    AVAssetTrack *track;
    NSArray<NSString *> *keys;
    AVAssetReader *reader;
    AVAssetReaderTrackOutput *output;
    id format;
    id image;
    size_t index, buffers;
    float nominal;
    dispatch_group_t work;
    atomic_bool stopping;
    int result;
}
@end

@implementation HFQwenVideoReader

- (void)load:(id<AVAsynchronousKeyValueLoading>)object keys:(NSArray<NSString *> *)names {
    keys = names;
    dispatch_group_t group = work;
    dispatch_group_enter(group);
    [object loadValuesAsynchronouslyForKeys:names completionHandler:^{ dispatch_group_leave(group); }];
}

- (int)start {
    NSError *error = nil;
    reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
    if (!reader) return failure(error);
    if (atomic_load(&stopping)) return Invalid;
    NSDictionary *settings = decode ? @{
        (__bridge NSString *)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
    } : nil;
    output = [[AVAssetReaderTrackOutput alloc] initWithTrack:track outputSettings:settings];
    if (!output) return Capacity;
    output.alwaysCopiesSampleData = NO;
    if (![reader canAddOutput:output]) return Unsupported;
    [reader addOutput:output];
    if (atomic_load(&stopping)) return Invalid;
    return [reader startReading] ? Ready : failure(reader.error);
}

// The caller polls between asset load, track load, start and each single
// buffer. All getters here have their corresponding asynchronous key loaded.
- (int)poll {
    if (!keys) return result;
    id<AVAsynchronousKeyValueLoading> object = track ? (id)track : asset;
    for (NSString *key in keys) {
        NSError *error = nil;
        if ([object statusOfValueForKey:key error:&error] != AVKeyValueStatusLoaded) return failure(error);
    }
    if (!track) {
        if (asset.tracks.count != 1 || asset.hasProtectedContent || !asset.readable ||
            !CGAffineTransformIsIdentity(asset.preferredTransform)) return Unsupported;
        if (!asset.providesPreciseDurationAndTiming) return Timing;
        track = asset.tracks.firstObject;
        if (![track.mediaType isEqual:AVMediaTypeVideo]) return Unsupported;
        [self load:track keys:@[@"enabled", @"preferredTransform", @"naturalSize", @"formatDescriptions",
                                @"timeRange", @"naturalTimeScale", @"nominalFrameRate"]];
        return Pending;
    }
    keys = nil;
    if (!track.enabled || !CGAffineTransformIsIdentity(track.preferredTransform) ||
        !CGSizeEqualToSize(track.naturalSize, CGSizeMake(spec.width, spec.height)) ||
        track.formatDescriptions.count != 1) return Unsupported;
    id source = track.formatDescriptions.firstObject;
    if (!sourceFormat((__bridge CMFormatDescriptionRef)source, spec)) return Unsupported;
    if (!decode) format = source;
    CMTimeRange range = track.timeRange;
    nominal = track.nominalFrameRate;
    if (!spec.duration || !spec.timescale || spec.timescale > INT32_MAX ||
        track.naturalTimeScale != (int32_t)spec.timescale ||
        !exact(range.start, 0, spec.timescale) ||
        !exact(range.duration, spec.count * spec.duration, spec.timescale) ||
        !isfinite(nominal) || nominal <= 0 || nominal != (float)((double)spec.timescale / spec.duration)) {
        return Timing;
    }
    if (spec.timescale > 60ULL * spec.duration) return Limit;
    dispatch_group_async(work, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            if (!atomic_load(&self->stopping)) self->result = [self start];
        }
    });
    return Pending;
}

- (int)check:(CMSampleBufferRef)sample target:(size_t)target {
    if (++buffers > 2 * spec.count + 16) return Limit;
    if (!CMSampleBufferIsValid(sample) || !CMSampleBufferDataIsReady(sample)) return Invalid;
    CMItemCount n = CMSampleBufferGetNumSamples(sample);
    CVPixelBufferRef pixels = CMSampleBufferGetImageBuffer(sample);
    if (n == 0 && !pixels && CMSampleBufferGetTotalSampleSize(sample) == 0) return Skip;
    if (n != 1 || index >= spec.count) return Invalid;
    CMTime duration = CMSampleBufferGetDuration(sample);
    CMTime dts = CMSampleBufferGetDecodeTimeStamp(sample);
    uint64_t pts = index * spec.duration;
    if (!exact(CMSampleBufferGetPresentationTimeStamp(sample), pts, spec.timescale) ||
        (!decode && CMTIME_IS_VALID(dts) && !exact(dts, pts, spec.timescale)) ||
        ((!decode || CMTIME_IS_VALID(duration)) && !exact(duration, spec.duration, spec.timescale))) {
        return Timing;
    }
    CMFormatDescriptionRef description = CMSampleBufferGetFormatDescription(sample);
    if (!description) return Invalid;
    if (!format) {
        if (!raster(description, spec, kCVPixelFormatType_32BGRA)) return Unsupported;
        format = (__bridge id)description;
    } else if (!CMFormatDescriptionEqual((__bridge CMFormatDescriptionRef)format, description)) {
        return Unsupported;
    }
    if (!decode) {
        if (pixels || !CMSampleBufferGetDataBuffer(sample) || !CMSampleBufferGetTotalSampleSize(sample)) {
            return Invalid;
        }
    } else {
        if (!pixels || CVPixelBufferIsPlanar(pixels) ||
            CVPixelBufferGetPixelFormatType(pixels) != kCVPixelFormatType_32BGRA ||
            CVPixelBufferGetWidth(pixels) != spec.width || CVPixelBufferGetHeight(pixels) != spec.height) {
            return Invalid;
        }
        size_t row = (size_t)spec.width * 4, stride = CVPixelBufferGetBytesPerRow(pixels);
        size_t allowance = (row + 255) & ~(size_t)255;
        size_t size = CVPixelBufferGetDataSize(pixels);
        // Never spend the separately reserved surface tail on a larger stride.
        if (stride > allowance || size > spec.surfaceBytes) return Limit;
        if (stride < row || size < stride * spec.height) return Invalid;
        if (index == target) image = (__bridge id)pixels;
    }
    index++;
    return image ? Ready : Skip;
}

- (int)read:(size_t)target {
    CMSampleBufferRef sample = [output copyNextSampleBuffer];
    if (!sample) {
        if (reader.status != AVAssetReaderStatusCompleted) return failure(reader.error);
        return index == spec.count ? End : Invalid;
    }
    int status = atomic_load(&stopping) ? Invalid : [self check:sample target:target];
    CFRelease(sample);
    return status;
}

// Copy directly into Rust's single, tightly packed allocation. No resize,
// rotation, row padding, alpha or additional color transform goes to V1.
- (int)copyRGB:(uint8_t *)dst length:(size_t)length {
    CVPixelBufferRef pixels = (__bridge CVPixelBufferRef)image;
    if (!pixels || length != (size_t)spec.width * spec.height * 3) return Invalid;
    if (CVPixelBufferLockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return Capacity;
    const uint8_t *base = CVPixelBufferGetBaseAddress(pixels);
    size_t stride = CVPixelBufferGetBytesPerRow(pixels);
    if (base) {
        for (size_t y = 0; y < spec.height; y++) {
            const uint8_t *src = base + y * stride;
            for (size_t x = 0; x < spec.width; x++, dst += 3, src += 4) {
                dst[0] = src[2];
                dst[1] = src[1];
                dst[2] = src[0];
            }
        }
    }
    CVReturn unlock = CVPixelBufferUnlockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly);
    image = nil;
    return base && unlock == kCVReturnSuccess ? Ready : Invalid;
}
@end

void *hf2q_video_create(const uint8_t *path, intptr_t length, HFVideoSpec spec, bool decode) {
    @autoreleasepool {
        NSURL *url = CFBridgingRelease(CFURLCreateFromFileSystemRepresentation(NULL, path, length, false));
        if (!url) return NULL;
        HFQwenVideoReader *video = [HFQwenVideoReader new];
        video->spec = spec;
        video->decode = decode;
        video->work = dispatch_group_create();
        atomic_init(&video->stopping, false);
        video->asset = [[AVURLAsset alloc] initWithURL:url options:@{
            AVURLAssetPreferPreciseDurationAndTimingKey: @YES,
            AVURLAssetReferenceRestrictionsKey: @(AVAssetReferenceRestrictionForbidAll),
            AVURLAssetShouldSupportAliasDataReferencesKey: @NO,
        }];
        if (!video->asset) return NULL;
        [video load:video->asset keys:@[@"tracks", @"hasProtectedContent", @"readable",
                                         @"preferredTransform", @"providesPreciseDurationAndTiming"]];
        return (__bridge_retained void *)video;
    }
}

bool hf2q_video_wait(void *handle) {
    HFQwenVideoReader *video = (__bridge HFQwenVideoReader *)handle;
    return dispatch_group_wait(video->work, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_MSEC)) == 0;
}

int hf2q_video_poll(void *handle, float *fps) {
    @autoreleasepool {
        HFQwenVideoReader *video = (__bridge HFQwenVideoReader *)handle;
        int result = [video poll];
        if (result == Ready) *fps = video->nominal;
        return result;
    }
}

void hf2q_video_read(void *handle, size_t target) {
    @autoreleasepool {
        HFQwenVideoReader *video = (__bridge HFQwenVideoReader *)handle;
        dispatch_group_async(video->work, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool {
                if (!atomic_load(&video->stopping)) video->result = [video read:target];
            }
        });
    }
}

int hf2q_video_rgb(void *handle, uint8_t *dst, size_t length) {
    @autoreleasepool {
        return [(__bridge HFQwenVideoReader *)handle copyRGB:dst length:length];
    }
}

void hf2q_video_destroy(void *handle) {
    @autoreleasepool {
        HFQwenVideoReader *video = (__bridge_transfer HFQwenVideoReader *)handle;
        atomic_store(&video->stopping, true);
        [video->asset cancelLoading];
        // AVAssetReader.h forbids cancelReading concurrently with a synchronous
        // copyNextSampleBuffer. Drain the one submitted call first, even on
        // cancellation. A blocked codec call cannot be forcibly preempted.
        dispatch_group_wait(video->work, DISPATCH_TIME_FOREVER);
        if (video->reader.status == AVAssetReaderStatusReading) [video->reader cancelReading];
    }
}
