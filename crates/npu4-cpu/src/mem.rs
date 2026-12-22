//! Host memory hints.

/// A copy of `src` backed by huge pages where possible: the hint comes before
/// the copy touches, and so allocates, the pages.
pub fn copy_to_hugepages<T: Copy>(src: &[T]) -> Vec<T> {
    let mut out = Vec::with_capacity(src.len());
    let spare: &[_] = out.spare_capacity_mut();
    advise_hugepage_slice(spare);
    out.extend_from_slice(src);
    out
}

/// Ask the kernel to back a large host buffer with 2 MiB transparent huge pages
/// (`MADV_HUGEPAGE`). No-op for buffers smaller than 2 MiB.
pub fn advise_hugepage_slice<T>(v: &[T]) {
    let len = std::mem::size_of_val(v);
    if len < 2 * 1024 * 1024 {
        return;
    }
    let page = 4096usize;
    let start = v.as_ptr() as usize & !(page - 1);
    let end = (v.as_ptr() as usize + len + page - 1) & !(page - 1);
    unsafe {
        libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE);
    }
}
