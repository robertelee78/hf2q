// Any video macOS can play, as upright RGB frames. Reads one local file and
// never follows a reference to another one.
#import <AVFoundation/AVFoundation.h>

// The asynchronous replacements only add a wait here.
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

typedef struct {
    uint32_t width, height;
    double duration, fps;
} HFVideo;

static AVAssetTrack *track(const char *path, AVURLAsset **asset) {
    NSURL *url = [NSURL fileURLWithPath:@(path)];
    *asset = [AVURLAsset URLAssetWithURL:url options:@{
        AVURLAssetPreferPreciseDurationAndTimingKey: @YES,
        AVURLAssetReferenceRestrictionsKey: @(AVAssetReferenceRestrictionForbidAll),
    }];
    return [*asset tracksWithMediaType:AVMediaTypeVideo].firstObject;
}

bool hf2q_video_open(const char *path, HFVideo *out) {
    @autoreleasepool {
        @try {
            AVURLAsset *asset = nil;
            AVAssetTrack *video = track(path, &asset);
            if (!video || !video.isDecodable) return false;
            CGRect frame = CGRectApplyAffineTransform(
                (CGRect){CGPointZero, video.naturalSize}, video.preferredTransform);
            out->width = (uint32_t)llround(fabs(frame.size.width));
            out->height = (uint32_t)llround(fabs(frame.size.height));
            out->duration = CMTimeGetSeconds(video.timeRange.duration);
            out->fps = video.nominalFrameRate;
            return true;
        } @catch (NSException *error) {
            return false;
        }
    }
}

// Calls `emit` with each frame, in order; it returns false to stop early.
bool hf2q_video_read(const char *path, const double *times, size_t count,
                     uint32_t width, uint32_t height,
                     bool (*emit)(void *, const uint8_t *), void *context) {
    @autoreleasepool {
        @try {
            AVURLAsset *asset = nil;
            AVAssetTrack *video = track(path, &asset);
            if (!video) return false;
            double start = CMTimeGetSeconds(video.timeRange.start);
            AVAssetImageGenerator *reader =
                [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
            reader.appliesPreferredTrackTransform = YES;
            // Never larger than the original.
            reader.maximumSize = CGSizeMake(width, height);
            size_t stride = (size_t)width * 4;
            NSMutableData *pixels = [NSMutableData dataWithLength:stride * height];
            for (size_t i = 0; i < count; i++) {
                @autoreleasepool {
                    CMTime time = CMTimeMakeWithSeconds(start + times[i], 90000);
                    reader.requestedTimeToleranceBefore = kCMTimeZero;
                    reader.requestedTimeToleranceAfter = kCMTimeZero;
                    CGImageRef image = [reader copyCGImageAtTime:time actualTime:NULL error:NULL];
                    if (!image) {
                        // A gap or a short last frame: take the nearest one.
                        reader.requestedTimeToleranceBefore = kCMTimePositiveInfinity;
                        reader.requestedTimeToleranceAfter = kCMTimePositiveInfinity;
                        image = [reader copyCGImageAtTime:time actualTime:NULL error:NULL];
                    }
                    if (!image) return false;
                    // The model learned from frames in their own colour space.
                    CGColorSpaceRef space = CGImageGetColorSpace(image);
                    bool own = space && CGColorSpaceGetModel(space) == kCGColorSpaceModelRGB &&
                               CGColorSpaceSupportsOutput(space);
                    space = own ? CGColorSpaceRetain(space)
                                : CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                    CGContextRef canvas = CGBitmapContextCreate(
                        pixels.mutableBytes, width, height, 8, stride, space,
                        (CGBitmapInfo)kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big);
                    CGColorSpaceRelease(space);
                    if (canvas) {
                        CGContextDrawImage(canvas, CGRectMake(0, 0, width, height), image);
                        CGContextRelease(canvas);
                    }
                    CGImageRelease(image);
                    if (!canvas || !emit(context, pixels.bytes)) return false;
                }
            }
            return true;
        } @catch (NSException *error) {
            return false;
        }
    }
}
