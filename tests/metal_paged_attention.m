// Standalone Apple Silicon test. Use the same ARC and framework flags as tests/metal_stack.m.
#import "../pkg/marrow_metal/metal_shim.m"

typedef struct {
    uint64_t heads, kv_heads, seq_q, head_dim, pos_offset, max_seq;
    float scale;
} AttentionShape;

static id<MTLBuffer> poisoned_buffer(size_t bytes) {
    id<MTLBuffer> b = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) abort();
    memset(b.contents, 0xff, bytes);
    return b;
}

static float sample_value(void) {
    static uint32_t state = 117;
    state = 1664525u * state + 1013904223u;
    return ((int)(state >> 22) - 512) / 512.f;
}

static int check_tile(unsigned count, unsigned prefix, unsigned groups) {
    const unsigned heads = 8, kv = heads / groups, width = 128;
    const unsigned used = prefix + count, blocks = (used + 15) / 16, capacity = blocks * 16;
    AttentionShape shape = {heads, kv, count, width, prefix, capacity, 1.f / sqrtf(width)};
    const size_t bytes = count * heads * width * sizeof(float);
    const size_t cache = capacity * kv * width * sizeof(__fp16);
    id<MTLBuffer> table = poisoned_buffer(blocks * sizeof(int32_t));
    int32_t *pages = table.contents;
    // Reverse page order, with a poisoned hole between adjacent physical pages.
    for (unsigned i = 0; i < blocks; ++i) pages[i] = 2 * (blocks - i) - 1;
    id<MTLBuffer> dense = poisoned_buffer(bytes), token = poisoned_buffer(bytes);
    for (unsigned t = 0; t < count; ++t)
        for (unsigned h = 0; h < heads; ++h)
            for (unsigned d = 0; d < width; ++d) {
                float x = sample_value();
                ((float *)dense.contents)[(h * count + t) * width + d] = x;
                ((float *)token.contents)[(t * heads + h) * width + d] = x;
            }
    id<MTLBuffer> flat[2], paged[2], out[2];
    for (int i = 0; i < 2; ++i) {
        flat[i] = poisoned_buffer(cache);
        paged[i] = poisoned_buffer(cache * 2);
        out[i] = poisoned_buffer(bytes);
        for (unsigned t = 0; t < used; ++t)
            for (unsigned h = 0; h < kv; ++h) {
                unsigned row = (pages[t / 16] * kv + h) * 16 + t % 16;
                for (unsigned d = 0; d < width; ++d) {
                    __fp16 x = sample_value();
                    ((__fp16 *)flat[i].contents)[(h * capacity + t) * width + d] = x;
                    ((__fp16 *)paged[i].contents)[row * width + d] = x;
                }
            }
    }
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    for (int i = 0; i < 2; ++i) {
        id<MTLComputePipelineState> pso = i ? g_mt_kv_fa128_paged_f16 : g_mt_kv_fa128_f16;
        if (!pso) return 1;
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pso];
        [e setBuffer:(i ? token : dense) offset:0 atIndex:0];
        for (int k = 0; k < 2; ++k) [e setBuffer:(i ? paged[k] : flat[k]) offset:0 atIndex:1 + k];
        [e setBuffer:out[i] offset:0 atIndex:3];
        [e setBytes:&shape length:sizeof(shape) atIndex:4];
        if (i) [e setBuffer:table offset:0 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((count + 31) / 32, heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"Attention dispatch failed %@", cb.error);
        return 1;
    }
    float *ref = out[0].contents, *got = out[1].contents;
    for (size_t i = 0; i < bytes / sizeof(float); ++i) {
        if (!isfinite(ref[i]) || !isfinite(got[i]) || fabsf(got[i] - ref[i]) > 1.e-6f) {
            fprintf(stderr, "count=%u prefix=%u groups=%u index=%zu dense=%g paged=%g\n",
                    count, prefix, groups, i, ref[i], got[i]);
            return 1;
        }
    }
    return 0;
}

static int check_failures(void) {
    NSError *oom = [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                      code:MTLCommandBufferErrorOutOfMemory userInfo:nil];
    NSError *other = [NSError errorWithDomain:NSCocoaErrorDomain code:oom.code userInfo:nil];
    if (mp_command_error(oom) != -52 || mp_command_error(other) != -51 ||
        mp_command_error(nil) != -51) return 1;
    // A split page, a new page, and a repeated slot in a failed command.
    int32_t table[] = {1, 2, 0}, before[] = {0, -1, 1};
    uint32_t refs[] = {1, 1, 1}, pos[] = {2, 0, 2};
    uint64_t slots[] = {0, 1, 0};
    MetalKvPagedPool p = {.h_block_table = table, .h_page_refcount = refs,
        .h_slot_pos = pos, .max_blocks_per_seq = 1, .pages_used = 3};
    mp_rollback_pages(&p, slots, before, 3);
    return table[0] != 0 || table[1] != -1 || table[2] != 0 ||
           refs[0] != 2 || refs[1] || refs[2] || p.pages_used != 1;
}

/* Force two growth boundaries with real shared buffers. Keep an occupied
   high-numbered page while reusing a lower hole, as a prefix cache does. */
static int check_growth(int32_t dtype) {
    uint64_t handles[4] = {0};
    uint32_t refs[5] = {1, 1, 0, 0, 0};
    uint32_t pos[2] = {16, 1};
    int32_t table[4] = {1, -1, 0, -1};
    uint64_t slots[2] = {0, 1};
    const uint64_t layers = 1, cols = 128, rows = 16;
    MetalKvPagedPool p = {
        .depth = layers, .kv_heads = 1, .head_dim = cols, .kv_dtype = dtype,
        .max_batch = 2, .max_seq = 32, .max_blocks_per_seq = 2,
        .total_pages = 5, .resident_pages = 2, .pages_used = 2,
        .h_slot_pos = pos, .h_block_table = table, .h_page_refcount = refs,
        .k_pool = handles, .v_pool = handles + 1,
        .k_scale_pool = handles + 2, .v_scale_pool = handles + 3
    };
    const int count = dtype == 2 ? 4 : 2;
    uint64_t before = marrow_metal_train_live_allocs();
    for (int i = 0; i < count; ++i) {
        size_t page = rows * (i < 2 ? cols * mp_elem_bytes(dtype) : sizeof(float));
        if (marrow_metal_train_alloc(2 * page, handles + i)) return 1;
        memset(mt_buf(handles[i]).contents, 0x31 + i, 2 * page);
    }
    if (mp_prevalidate_batch_pages(&p, slots, 2) || p.resident_pages != 4 ||
        p.pages_used != 2 || table[1] != -1 || mp_alloc_page(&p) != 2) return 1;
    refs[0] = 0;
    p.pages_used--;
    if (mp_alloc_page(&p) != 0 || mp_reserve_pages(&p, 3) != -6 ||
        p.resident_pages != 4 || mp_reserve_pages(&p, 2) || p.resident_pages != 5) return 1;
    for (int i = 0; i < count; ++i) {
        size_t page = rows * (i < 2 ? cols * mp_elem_bytes(dtype) : sizeof(float));
        id<MTLBuffer> b = mt_buf(handles[i]);
        if (b.length < 5 * page) return 1;
        for (size_t j = 0; j < 2 * page; ++j)
            if (((uint8_t *)b.contents)[j] != 0x31 + i) return 1;
        if (mp_grow_buffer(handles[i], g_device.maxBufferLength + 1u) != -53 ||
            mt_buf(handles[i]) != b) return 1;
        marrow_metal_train_free(handles[i]);
    }
    return marrow_metal_train_live_allocs() != before;
}

int main(void) {
    @autoreleasepool {
        if (check_failures()) return 1;
        puts("PASS Metal error classification and page rollback");
        if (mt_kv_init_pipelines() != 0) return 1;
        for (int32_t dtype = 0; dtype <= 2; ++dtype) {
            if (check_growth(dtype)) return 1;
        }
        puts("PASS Metal KV pool growth, preservation, limits and page reuse");
        const unsigned cases[][3] = {
            {16, 0, 1}, {31, 15, 2}, {32, 16, 4}, {33, 31, 8},
            {127, 129, 2}, {128, 512, 4}, {17, 1023, 4},
            {511, 1025, 4}, {512, 8191, 4}
        };
        for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
            if (check_tile(cases[i][0], cases[i][1], cases[i][2])) return 1;
        }
        puts("PASS Metal paged FP16 vs dense on nine attention layouts");
        return 0;
    }
}
