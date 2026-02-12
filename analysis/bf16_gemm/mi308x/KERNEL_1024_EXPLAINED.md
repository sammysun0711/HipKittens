# kernel_1024.cpp — Minimal Example & Diagrams

## 1. What the kernel computes

**Formula:** `C = A × Bᵀ` (matrix multiply with B transposed)

- **A**: shape `M×K` = 1024×1024 (bf16)
- **B**: shape `N×K` = 1024×1024 (bf16) → **Bᵀ** is K×N
- **C**: shape `M×N` = 1024×1024 (bf16)

So each output element is a dot product along K:
`C[m,n] = Σ_k A[m,k] * B[n,k]`.

---

## 2. Minimal example (one output block)

Take **one thread block** responsible for one 128×128 tile of C.

- **BLOCK_SIZE = 128**, **K_STEP = 64**
- This block computes `C[row*128 : (row+1)*128, col*128 : (col+1)*128]`.

### Sizes (one block)

| Item        | Shape    | Meaning |
|------------|----------|--------|
| Output tile (C) | 128×128 | One block’s part of C |
| A tile (per K-step) | 128×64 | One block’s rows of A, 64 columns in K |
| B tile (per K-step) | 128×64 | One block’s rows of B (same 64 in K after Bᵀ) |

**Minimal numeric example (one block, one K-tile):**

- `row = 0`, `col = 0` → block (0,0)
- It needs:
  - **A**[0:128, 0:64] and **B**[0:128, 0:64]
- It computes:
  - **C**[0:128, 0:128] += **A**[0:128, 0:64] × **B**[0:128, 0:64]ᵀ  
  (then same for K 64:128, 128:192, … and sums into the same C tile).

So **one block** = one (row, col) index → one 128×128 output tile, by sweeping over 16 K-tiles of size 64.

---

## 3. Diagram: Matrix shapes and one block’s tiles

```
                    K = 1024
        ┌─────────────────────────────────────┐
        │                                     │
   M    │     A (1024×1024)                   │
 1024   │     One block uses:                 │
        │     row*128 : (row+1)*128           │
        │     ┌───────┐                        │
        │     │ 128×64│  per K-step            │
        │     │  tile │                        │
        │     └───────┘                        │
        └─────────────────────────────────────┘

                    K = 1024
        ┌─────────────────────────────────────┐
   N    │     B (1024×1024)                   │
 1024   │     One block uses:                 │
        │     col*128 : (col+1)*128           │
        │     ┌───────┐                        │
        │     │ 128×64│  per K-step            │
        │     │  tile │  (Bᵀ → 64×128 used)    │
        │     └───────┘                        │
        └─────────────────────────────────────┘

        C = A × Bᵀ    →    C is M×N = 1024×1024

        One block (row,col) writes:
        ┌─────────────────┐
        │   128 × 128     │  = C[row*128:(row+1)*128, col*128:(col+1)*128]
        │   output tile   │
        └─────────────────┘
```

---

## 4. Diagram: Grid of blocks (who does which tile of C)

For M = N = 1024, BLOCK_SIZE = 128:

- **Grid:** 8×8 = 64 blocks (conceptually (N/BLOCK_SIZE) × (M/BLOCK_SIZE)).
- Each cell below is one 128×128 tile of C; each is computed by one block (after swizzling, the logical (row,col) is as below).

```
        col 0    col 1    col 2   ...   col 7
       ┌────────┬────────┬────────┬─────┬────────┐
row 0  │ Block  │ Block  │ Block  │     │ Block  │
       │ (0,0)  │ (0,1)  │ (0,2)  │     │ (0,7)  │
       ├────────┼────────┼────────┼─────┼────────┤
row 1  │ (1,0)  │ (1,1)  │  ...   │     │ (1,7)  │
       ├────────┼────────┼────────┼─────┼────────┤
  ...  │  ...   │  ...   │  ...   │     │  ...   │
       ├────────┼────────┼────────┼─────┼────────┤
row 7  │ (7,0)  │ (7,1)  │  ...   │     │ (7,7)  │
       └────────┴────────┴────────┴─────┴────────┘
```

---

## 4b. Chiplet swizzle and L2 swizzle (within XCD)

The kernel remaps the logical **workgroup ID (wgid)** in two steps so that (1) consecutive blocks run on the **same XCD** (chiplet), and (2) within that XCD, blocks are ordered for **L2 reuse** (same rows of A reused across blocks).

### XCD (chiplet) and why we swizzle

On AMD CDNA3 (e.g. MI325x), the GPU is made of **multiple chiplets** (XCDs). Each XCD has its own **L2 cache**. By default, blocks are assigned to CUs in **round-robin** over XCDs: block 0 → XCD0, block 1 → XCD1, block 2 → XCD2, … So consecutive wgids run on **different** chiplets and do not share L2. The **chiplet swizzle** reassigns wgids so that **chunks** of consecutive blocks run on the **same** XCD, improving locality and L2 reuse.

### Chiplet swizzle: `chiplet_transform_chunked(wgid, NUM_WGS, NUM_XCDS, WGM*WGM)`

- **NUM_XCDS**: number of chiplets (e.g. 4 or 8, from `util.cuh`).
- **Chunk size**: `WGM*WGM` = 16 here; we assign blocks to XCDs in chunks of 16 (per XCD).
- **Effect**: Instead of round-robin (0→XCD0, 1→XCD1, 2→XCD2, 3→XCD3, 4→XCD0, …), we pack so that the **first 16 blocks** (wgid 0..15) run on **XCD0**, the next 16 on **XCD1**, etc.

**Idea (simplified):**

- Original: `xcd = wgid % NUM_XCDS`, `local_pid = wgid / NUM_XCDS` (stride-NUM_XCDS assignment).
- We regroup by **chunks of chunk_size** within each XCD: `chunk_idx = local_pid / chunk_size`, `pos_in_chunk = local_pid % chunk_size`.
- New wgid: `chunk_idx * (NUM_XCDS * chunk_size) + xcd * chunk_size + pos_in_chunk`.

So all blocks that originally belonged to “chunk 0” on each XCD are renumbered to **consecutive** wgids and therefore scheduled together on the same XCD (in practice, consecutive wgids end up on the same chiplet).

**Minimal example** (NUM_XCDS=4, chunk_size=16):

```
  Before (round-robin):     After (chunked by XCD):
  wgid   →  XCD             wgid   →  (same blocks, reordered)
  0,4,8,12,...  → XCD0      0,1,2,...,15   →  all from XCD0 (chunk 0)
  1,5,9,13,...  → XCD1      16,17,...,31   →  all from XCD1 (chunk 0)
  2,6,10,...   → XCD2      32,33,...,47   →  all from XCD2 (chunk 0)
  3,7,11,...   → XCD3      48,49,...,63   →  all from XCD3 (chunk 0)
```

So **consecutive wgids** (e.g. 0..15) now map to the **same XCD**, improving L2 locality for the next step.

### L2 swizzle: “group M” / window within the same XCD

After the chiplet swizzle we have a new **wgid**. We then map wgid → **(pid_m, pid_n)** so that blocks that share the **same rows of A** (same M window) are close in wgid. That way, blocks running on the same XCD tend to touch the **same A rows** → **L2 cache reuse** for A.

- **num_pid** = number of 128-wide “panels” along M = `ceil_div(M, BLOCK_SIZE)` = 8.
- **num_wgid_in_group** = `WGM * num_pid` = 4×8 = **32** → we process wgids in groups of 32.
- **group_id** = `wgid / 32` → which group of 32.
- **first_pid_m** = `group_id * WGM` → first row index (in units of 128) for this group.
- **group_size_m** = `min(num_pid - first_pid_m, WGM)` → height of the current M-window (at most WGM = 4 panels).
- Within the group we assign:
  - **pid_m** = `first_pid_m + (wgid % 32) % group_size_m`  → row in [first_pid_m, first_pid_m + group_size_m).
  - **pid_n** = `(wgid % 32) / group_size_m`  → column in [0, num_pid).

So within each group of 32 wgids we iterate over a **small M-window** (up to 4 rows) and **all** N columns in that window. Consecutive wgids thus share the same **A rows** (same 128×1024 or 256×1024 stripe of A), which sit in L2 of the same XCD.

**Minimal example** (M=N=1024, BLOCK_SIZE=128, WGM=4):

- num_pid = 8, num_wgid_in_group = 32.
- **group_id = 0** (wgid 0..31): first_pid_m = 0, group_size_m = 4.
  - wgid 0..3   → (pid_m, pid_n) = (0,0),(1,0),(2,0),(3,0)
  - wgid 4..7   → (0,1),(1,1),(2,1),(3,1)
  - …
  - wgid 28..31 → (0,7),(1,7),(2,7),(3,7)
- So the first 32 blocks cover **rows 0..3** (M indices 0..511) and **all 8 columns** (N). They all read the **same A rows** (0..511) → good L2 reuse on that XCD.
- **group_id = 1** (wgid 32..63): first_pid_m = 4, group_size_m = 4 → rows 4..7, same idea.

**Diagram (L2 “group M” ordering for one group of 32 wgids):**

```
  C output grid (logical tiles 128×128):

       col 0   col 1   col 2  ...  col 7
  row 0  [0]     [4]     [8]   ...  [28]     ← same A rows 0:128
  row 1  [1]     [5]     [9]   ...  [29]     ← same A rows 128:256
  row 2  [2]     [6]    [10]   ...  [30]     ← same A rows 256:384
  row 3  [3]     [7]    [11]   ...  [31]     ← same A rows 384:512
         ↑
  Numbers in [.] are wgids 0..31 in this group. All use A[0:512, :] → L2 reuse.
```

**Summary**

| Step | What it does |
|------|----------------|
| **Chiplet swizzle** | Remap wgid so **consecutive** blocks run on the **same XCD** (chunks of 16 per XCD). |
| **L2 swizzle** | Map wgid → (pid_m, pid_n) so that within each group of 32, blocks share the **same M-window** (same A rows) → **better L2 reuse for A** on that XCD. |

---

## 5. Diagram: One block — 8 warps, 128×128 output tile

One block has **8 warps** (512 threads). Warps are arranged in a **2×4** grid over the 128×128 tile. Each warp computes a **32×32** sub-tile (REG_BLOCK = 32).

```
        128 columns (one block’s C tile)
     ┌──────┬──────┬──────┬──────┐
     │ W0   │ W1   │ W2   │ W3   │   warp_col 0..3
  32 ├──────┼──────┼──────┼──────┤   warp_row = 0
     │ 32×32│ 32×32│ 32×32│ 32×32│
128  ├──────┼──────┼──────┼──────┤
     │ W4   │ W5   │ W6   │ W7   │   warp_row = 1
  32 ├──────┼──────┼──────┼──────┤
     │ 32×32│ 32×32│ 32×32│ 32×32│
     └──────┴──────┴──────┴──────┘

  warp_id = warp_row*4 + warp_col   →   0..7
```

So:
- **Warp 0**: C tile (0:32, 0:32); **Warp 1**: (0:32, 32:64); … **Warp 7**: (32:64, 96:128).
- The kernel uses **two** accumulator blocks (e.g. warp_row 0 and warp_row 2 in a larger layout); in this 8-warp case you can think of two “rows” of warps each doing 32×32 work.

---

## 6. Diagram: Data flow (global → shared → registers → MMA)

```
  Global memory                Shared memory              Registers
  ─────────────                ──────────────              ─────────

  A[row*128:...,  k*64:(k+1)*64]     As (128×64)     →   tiles[] (per warp)
       │                                ↑                        │
       │    load_global_to_register_    │    load(subtile)        │
       └────── buffer (next tile) ─────┴──→ then store buffer   │
                                        │    into As/Bs          │
  B[col*128:...,  k*64:(k+1)*64]     Bs (128×64)     →   tiles[]            │
       │                                ↑                        │
       └────── (same pipeline) ─────────┴────────────────────────┘
                                                                 │
                                                                 ▼
                                              mma_ABt(C_accum, tiles, tiles)
                                                                 │
                                                                 ▼
                                              C_accum (float) → later store to C
```

- **As / Bs**: one 128×64 tile each in shared memory (current K-step).
- **Register buffers**: hold the *next* 128×64 tile so global loads are coalesced; then they are written into As/Bs for the next iteration.
- **tiles[]**: each warp’s 32×16 (or similar) subtiles from As/Bs for MMA.
- **C_accum**: float accumulators; finally written to global C.

---

## 7. Diagram: Pipeline over K (ping-pong)

K is split into 16 steps of 64. Iteration `tile` uses the K-range `[tile*64, (tile+1)*64]`.

```
  Time ───────────────────────────────────────────────────────────→

  tile=0:
     [Load A,B for tile 0 into As, Bs]  (before loop: first load)
     barrier
     [Load tile 0 from As,Bs → registers]  [Prefetch A,B for tile 1 → buffers]
     barrier
     [Store buffers → As, Bs for tile 1]
     [MMA tile 0 → C_accum]
     barrier

  tile=1:
     [Load tile 1 from As,Bs → registers]  [Prefetch A,B for tile 2 → buffers]
     barrier
     [Store buffers → As, Bs for tile 2]
     [MMA tile 1 → C_accum]
     barrier

  ... same for tile=2..14 ...

  tile=15 (epilogue):
     [Load tile 15 from As,Bs → registers]   (no next tile)
     [MMA tile 15 → C_accum]
     [Store C_accum → global C]
```

So: **current** K-tile lives in shared (As, Bs); warps **load** from shared into **registers**, do **MMA** into **C_accum**, while in parallel the **next** K-tile is loaded from global into **register buffers** and then **stored** into shared for the next iteration.

---

## 8. Minimal “by the numbers” summary

| Symbol       | Value  | Meaning |
|-------------|--------|--------|
| M, K, N     | 1024   | Matrix dimensions |
| BLOCK_SIZE  | 128    | Output tile size per block (128×128 in C) |
| K_STEP      | 64     | K dimension per inner tile |
| num_tiles   | 16     | K / K_STEP |
| Warps/block | 8      | 2×4 over the 128×128 tile |
| Sub-tile    | 32×32  | Per warp (REG_BLOCK×REG_BLOCK) |
| Shared      | 2× (128×64 bf16) | As, Bs |
| Chiplet swizzle | NUM_XCDS, WGM²=16 | Consecutive wgids on same XCD |
| L2 swizzle  | WGM=4, num_wgid_in_group=32 | (pid_m, pid_n) so same M-window shares A in L2 |

One block = one (row, col) → one 128×128 tile of C, by accumulating 16 products of 128×64 (A) × 64×128 (Bᵀ) along K. Row/col come from the chiplet + L2 swizzle (Section 4b).
