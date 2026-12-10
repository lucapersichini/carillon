//! Benchmark-only System allocator instrumentation, never linked into production.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};
pub struct Counter;
static ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOC: AtomicUsize = AtomicUsize::new(0);
static ZERO: AtomicUsize = AtomicUsize::new(0);
static REALLOC: AtomicUsize = AtomicUsize::new(0);
static FREE: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
// SAFETY: all allocation/deallocation operations delegate the original pointer,
// layout and size unchanged to System. Counters do not allocate or dereference
// pointers. No extra headers/alignment changes or pointer ownership are added.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: caller satisfies GlobalAlloc's layout contract; forwarded unchanged.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && ACTIVE.load(Ordering::Relaxed) {
            ALLOC.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        ptr
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: same delegation as alloc, preserving zero initialization.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() && ACTIVE.load(Ordering::Relaxed) {
            ZERO.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ACTIVE.load(Ordering::Relaxed) {
            FREE.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: pointer/layout are the original System allocation pair from caller.
        unsafe { System.dealloc(ptr, layout) };
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: valid original allocation/layout/new size, forwarded unchanged.
        let next = unsafe { System.realloc(ptr, layout, size) };
        if !next.is_null() && ACTIVE.load(Ordering::Relaxed) {
            REALLOC.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(size, Ordering::Relaxed);
        }
        next
    }
}
#[derive(Debug)]
pub struct Counts {
    pub alloc: usize,
    pub zero: usize,
    pub realloc: usize,
    pub free: usize,
    pub requested_bytes: usize,
}
struct Scope;
impl Drop for Scope {
    fn drop(&mut self) {
        ACTIVE.store(false, Ordering::SeqCst);
    }
}
pub fn measure<T>(f: impl FnOnce() -> T) -> (T, Counts) {
    assert!(
        !ACTIVE.load(Ordering::SeqCst),
        "nested allocator measurement"
    );
    for counter in [&ALLOC, &ZERO, &REALLOC, &FREE, &BYTES] {
        counter.store(0, Ordering::SeqCst);
    }
    ACTIVE.store(true, Ordering::SeqCst);
    let scope = Scope;
    let result = f();
    drop(scope);
    (
        result,
        Counts {
            alloc: ALLOC.load(Ordering::SeqCst),
            zero: ZERO.load(Ordering::SeqCst),
            realloc: REALLOC.load(Ordering::SeqCst),
            free: FREE.load(Ordering::SeqCst),
            requested_bytes: BYTES.load(Ordering::SeqCst),
        },
    )
}
#[cfg(test)]
mod tests {
    #[test]
    fn allocation_reallocation_and_contents_are_preserved() {
        let (sum, counts) = super::measure(|| {
            let mut values = Vec::<u64>::with_capacity(4);
            values.extend([1, 2, 3, 4]);
            values.reserve(16);
            values.push(5);
            std::hint::black_box(values.iter().sum::<u64>())
        });
        assert_eq!(sum, 15);
        assert!(counts.alloc >= 1);
        assert!(counts.realloc >= 1);
        assert!(counts.free >= 1);
        assert!(counts.requested_bytes >= 32 + 20 * 8);
        let (_, outside) = super::measure(|| std::hint::black_box(1));
        assert_eq!(outside.alloc + outside.zero + outside.realloc, 0);
    }
}
