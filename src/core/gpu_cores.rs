//! The number of GPU cores, which Metal does not tell but the I/O registry does.
use std::ffi::{c_char, c_void};
use std::sync::OnceLock;

#[link(name = "IOKit", kind = "framework")]
extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(port: u32, matching: *mut c_void) -> u32;
    fn IORegistryEntryCreateCFProperty(
        entry: u32,
        key: *const c_void,
        allocator: *const c_void,
        options: u32,
    ) -> *const c_void;
    fn IOObjectRelease(object: u32) -> i32;
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFStringCreateWithCString(
        allocator: *const c_void,
        text: *const c_char,
        encoding: u32,
    ) -> *const c_void;
    fn CFGetTypeID(value: *const c_void) -> usize;
    fn CFNumberGetTypeID() -> usize;
    fn CFNumberGetValue(number: *const c_void, kind: isize, value: *mut c_void) -> u8;
    fn CFRelease(value: *const c_void);
}

const UTF8: u32 = 0x0800_0100; // kCFStringEncodingUTF8
const SINT32: isize = 3; // kCFNumberSInt32Type

/// None if macOS does not say.
pub fn count() -> Option<u32> {
    static COUNT: OnceLock<Option<u32>> = OnceLock::new();
    *COUNT.get_or_init(read)
}

fn read() -> Option<u32> {
    // SAFETY: the strings end with zero. IOServiceGetMatchingService takes the
    // dictionary over. What is created here is checked for null and released
    // once, and the value is read only as the number that it says it is.
    unsafe {
        let matching = IOServiceMatching(c"AGXAccelerator".as_ptr());
        if matching.is_null() {
            return None;
        }
        let gpu = IOServiceGetMatchingService(0, matching);
        if gpu == 0 {
            return None;
        }
        let mut cores = 0i32;
        let mut found = false;
        let key = CFStringCreateWithCString(std::ptr::null(), c"gpu-core-count".as_ptr(), UTF8);
        if !key.is_null() {
            let value = IORegistryEntryCreateCFProperty(gpu, key, std::ptr::null(), 0);
            if !value.is_null() {
                found = CFGetTypeID(value) == CFNumberGetTypeID()
                    && CFNumberGetValue(value, SINT32, (&raw mut cores).cast()) != 0;
                CFRelease(value);
            }
            CFRelease(key);
        }
        IOObjectRelease(gpu);
        u32::try_from(cores).ok().filter(|&n| found && n > 0)
    }
}
