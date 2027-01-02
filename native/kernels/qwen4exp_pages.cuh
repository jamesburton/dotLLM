// Paged K/V addressing for the qwen4exp QSA gather kernels (#2299 S2). A layer's K (or V, or norm) array is a device table of page base addresses, one 8-byte entry per page of
// 1 << shift positions, filled by the host as pages are allocated. A position's row is then entry[pos >> shift] + (pos & mask) * rowElems. The per-key cost is one (L1-cached)
// 8-byte load of the entry plus a shift and a mask; a contiguous cache is the degenerate table of one page that holds the whole window.
// OFF1 (test seam, false in every production entry): the page index is taken one position late, so the last row of every page is read from the NEXT page's first row.
#pragma once

template <typename T, bool OFF1 = false>
__device__ __forceinline__ const T* q4e_page_row(const unsigned long long* __restrict__ pages, int key, int shift, size_t rowElems)
{
    const unsigned k = (unsigned)key;
    const unsigned pi = OFF1 ? ((k + 1u) >> shift) : (k >> shift);
    return reinterpret_cast<const T*>(pages[pi]) + (size_t)(k & ((1u << shift) - 1u)) * rowElems;
}
