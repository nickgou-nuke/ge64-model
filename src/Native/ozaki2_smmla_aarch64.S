// SPDX-License-Identifier: Apache-2.0
// Arm64 (aarch64) i8mm SMMLA 8x8 INT8->INT32 micro-kernel (Kouya 2026, Sec. 8.2).
//
// void ozaki2_smmla_8x8_kernel(
//     int32_t *C,        // x0: 8x8 output tile (row-major, stride ldc elements)
//     int64_t ldc,       // x1: leading dimension of C in int32 elements
//     const int8_t *PA,  // x2: packed A panel (64 bytes per k-group of 8)
//     const int8_t *PB,  // x3: packed B panel (64 bytes per k-group of 8)
//     int64_t KB8        // x4: number of k-groups of 8 (K / 8)
// );

    .arch armv8.2-a+i8mm
    .text
    .align 4
    .global ozaki2_smmla_8x8_kernel
    .type ozaki2_smmla_8x8_kernel, %function

ozaki2_smmla_8x8_kernel:
    // Save callee-saved d8..d15 (64 bytes)
    stp     d8,  d9,  [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    // Zero all 16 2x2 int32 accumulators (v0..v15)
    movi    v0.4s,  #0
    movi    v1.4s,  #0
    movi    v2.4s,  #0
    movi    v3.4s,  #0
    movi    v4.4s,  #0
    movi    v5.4s,  #0
    movi    v6.4s,  #0
    movi    v7.4s,  #0
    movi    v8.4s,  #0
    movi    v9.4s,  #0
    movi    v10.4s, #0
    movi    v11.4s, #0
    movi    v12.4s, #0
    movi    v13.4s, #0
    movi    v14.4s, #0
    movi    v15.4s, #0

    cbz     x4, .Lstore_tile

    .align 4
.Lk_loop:
    ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x2], #64
    ld1     {v20.16b, v21.16b, v22.16b, v23.16b}, [x3], #64

    // Row pair r = 0 (rows 0..1)
    smmla   v0.4s,  v16.16b, v20.16b
    smmla   v1.4s,  v16.16b, v21.16b
    smmla   v2.4s,  v16.16b, v22.16b
    smmla   v3.4s,  v16.16b, v23.16b

    // Row pair r = 1 (rows 2..3)
    smmla   v4.4s,  v17.16b, v20.16b
    smmla   v5.4s,  v17.16b, v21.16b
    smmla   v6.4s,  v17.16b, v22.16b
    smmla   v7.4s,  v17.16b, v23.16b

    // Row pair r = 2 (rows 4..5)
    smmla   v8.4s,  v18.16b, v20.16b
    smmla   v9.4s,  v18.16b, v21.16b
    smmla   v10.4s, v18.16b, v22.16b
    smmla   v11.4s, v18.16b, v23.16b

    // Row pair r = 3 (rows 6..7)
    smmla   v12.4s, v19.16b, v20.16b
    smmla   v13.4s, v19.16b, v21.16b
    smmla   v14.4s, v19.16b, v22.16b
    smmla   v15.4s, v19.16b, v23.16b

    subs    x4, x4, #1
    b.ne    .Lk_loop

.Lstore_tile:
    // Byte stride = ldc * 4
    lsl     x5, x1, #2
    mov     x6, x0

    // r = 0 (rows 0, 1)
    trn1    v24.2d, v0.2d, v1.2d
    trn1    v25.2d, v2.2d, v3.2d
    trn2    v26.2d, v0.2d, v1.2d
    trn2    v27.2d, v2.2d, v3.2d
    st1     {v24.4s, v25.4s}, [x6]
    add     x6, x6, x5
    st1     {v26.4s, v27.4s}, [x6]
    add     x6, x6, x5

    // r = 1 (rows 2, 3)
    trn1    v24.2d, v4.2d, v5.2d
    trn1    v25.2d, v6.2d, v7.2d
    trn2    v26.2d, v4.2d, v5.2d
    trn2    v27.2d, v6.2d, v7.2d
    st1     {v24.4s, v25.4s}, [x6]
    add     x6, x6, x5
    st1     {v26.4s, v27.4s}, [x6]
    add     x6, x6, x5

    // r = 2 (rows 4, 5)
    trn1    v24.2d, v8.2d,  v9.2d
    trn1    v25.2d, v10.2d, v11.2d
    trn2    v26.2d, v8.2d,  v9.2d
    trn2    v27.2d, v10.2d, v11.2d
    st1     {v24.4s, v25.4s}, [x6]
    add     x6, x6, x5
    st1     {v26.4s, v27.4s}, [x6]
    add     x6, x6, x5

    // r = 3 (rows 6, 7)
    trn1    v24.2d, v12.2d, v13.2d
    trn1    v25.2d, v14.2d, v15.2d
    trn2    v26.2d, v12.2d, v13.2d
    trn2    v27.2d, v14.2d, v15.2d
    st1     {v24.4s, v25.4s}, [x6]
    add     x6, x6, x5
    st1     {v26.4s, v27.4s}, [x6]

    // Restore callee-saved d8..d15
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8,  d9,  [sp], #64
    ret

    .size ozaki2_smmla_8x8_kernel, .-ozaki2_smmla_8x8_kernel
    .section .note.GNU-stack,"",@progbits
