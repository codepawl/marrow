/* Shared by the CUDA and Metal runners. Only publish a complete MRW1 file. */
#ifndef MARROW_PACK_WRITER_H
#define MARROW_PACK_WRITER_H

#include <errno.h>
#ifdef _WIN32
extern int __stdcall MoveFileExA(const char*, const char*, uint32_t);
#endif

typedef struct {
    FILE* output;
    FILE* input;
    char path[2048];
    char temp[2052];
    uint8_t* buffer;
} MrwWriter;

static int mrw_can_replace(const char* path) {
    FILE* old = fopen(path, "rb");
    if (!old) return errno == ENOENT;
    uint8_t magic[8];
    int ok = fread(magic, 1, sizeof(magic), old) == sizeof(magic)
        && memcmp(magic, "MRW1\0\0\0", sizeof(magic)) == 0;
    fclose(old);
    return ok;
}

uint64_t marrow_fs_wopen(const uint8_t* path, uint64_t len, const uint8_t* input, uint64_t input_len) {
    if (!len || len >= sizeof(((MrwWriter*)0)->path)) return 0;
    MrwWriter* w = (MrwWriter*)calloc(1, sizeof(*w));
    if (!w) return 0;
    memcpy(w->path, path, (size_t)len);
    snprintf(w->temp, sizeof(w->temp), "%s.tmp", w->path);
    if (mrw_can_replace(w->path)) w->input = marrow_open_slice(input, input_len);
    if (w->input) w->output = fopen(w->temp, "wbx");
    if (!w->output) {
        if (w->input) fclose(w->input);
        free(w);
        return 0;
    }
    return (uint64_t)(uintptr_t)w;
}

int32_t marrow_fs_write(uint64_t handle, const uint8_t* src, uint64_t count) {
    MrwWriter* w = (MrwWriter*)(uintptr_t)handle;
    if (!w) return -1;
    return !count || fwrite(src, 1, (size_t)count, w->output) == count ? 0 : -2;
}

static int mrw_seek(FILE* file, uint64_t offset) {
#ifdef _WIN32
    return _fseeki64(file, (int64_t)offset, SEEK_SET);
#else
    return fseeko(file, (off_t)offset, SEEK_SET);
#endif
}

int32_t marrow_fs_wseek(uint64_t handle, uint64_t offset) {
    MrwWriter* w = (MrwWriter*)(uintptr_t)handle;
    return w && !mrw_seek(w->output, offset) ? 0 : -1;
}

/* Unchanged tensors can be larger than the whole GPU budget. Stream them. */
int32_t marrow_fs_copy_range(uint64_t handle, uint64_t offset, uint64_t count) {
    MrwWriter* w = (MrwWriter*)(uintptr_t)handle;
    const size_t chunk = 4u * 1024u * 1024u;
    if (!w || mrw_seek(w->input, offset)) return -1;
    if (!w->buffer) w->buffer = (uint8_t*)malloc(chunk);
    if (!w->buffer) return -2;
    while (count) {
        size_t n = count < chunk ? (size_t)count : chunk;
        if (fread(w->buffer, 1, n, w->input) != n) return -3;
        if (fwrite(w->buffer, 1, n, w->output) != n) return -4;
        count -= n;
    }
    return 0;
}

/* Transpose one block of experts at a time. Read long runs from each
   projection so packing from a hard drive does not seek for every slice. */
int32_t marrow_fs_copy_experts(uint64_t handle, uint64_t count,
    uint64_t gate, uint64_t ng, uint64_t up, uint64_t nu, uint64_t down, uint64_t nd) {
    MrwWriter* w = (MrwWriter*)(uintptr_t)handle;
    const uint64_t offsets[] = {gate, up, down};
    const uint64_t lengths[] = {ng, nu, nd};
    size_t slice[3], stride = 0;
    if (!w || !count) return -1;
    for (int j = 0; j < 3; ++j) {
        if (!lengths[j] || lengths[j] % count || offsets[j] > INT64_MAX - lengths[j]) return -1;
        uint64_t bytes = lengths[j] / count;
        if (bytes > SIZE_MAX - stride) return -1;
        slice[j] = (size_t)bytes;
        stride += slice[j];
    }
    size_t capacity = (32u * 1024u * 1024u) / stride;
    if (!capacity) {
        for (uint64_t e = 0; e < count; ++e) {
            for (int j = 0; j < 3; ++j) {
                if (marrow_fs_copy_range(handle, offsets[j] + e * slice[j], slice[j])) return -2;
            }
        }
        return 0;
    }
    if (capacity > count) capacity = (size_t)count;
    uint8_t* buf = (uint8_t*)malloc(capacity * stride);
    if (!buf) return -2;
    int rc = -3;
    for (uint64_t e = 0; e < count; e += capacity) {
        size_t n = count - e < capacity ? (size_t)(count - e) : capacity;
        uint8_t* part[3] = {buf, buf + n * slice[0], buf + n * (slice[0] + slice[1])};
        for (int j = 0; j < 3; ++j) {
            if (mrw_seek(w->input, offsets[j] + e * slice[j]) ||
                fread(part[j], slice[j], n, w->input) != n) goto done;
        }
        for (size_t i = 0; i < n; ++i) {
            for (int j = 0; j < 3; ++j) {
                if (fwrite(part[j] + i * slice[j], slice[j], 1, w->output) != 1) goto done;
            }
        }
    }
    rc = 0;
done:
    free(buf);
    return rc;
}

/* Streams a Q4_K tensor into planar MRW_TYPE_Q4_G256 (type 100, 136 B / 256 elems):
 *   section 1: rows * nb * 128 B raw Q4_K qs nibbles (blk + 16..144)
 *   section 2: rows * nb * 8 B float2(d_f32 * sc0, dmin_f32 * m0)
 * Verifies every super-block has uniform sc[0..7] and uniform m[0..7] first;
 * if any block is non-uniform, sets *out_converted = 0 without writing anything. */
static float mrw_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (uint32_t)((h >> 10) & 31u);
    uint32_t m = (uint32_t)(h & 1023u);
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) { bits = s; }
        else {
            e = 1u;
            while ((m & 1024u) == 0u) { m <<= 1; e--; }
            m &= 1023u;
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint16_t mrw_f32_to_f16_rne(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu);
    uint32_t frac = bits & 0x7FFFFFu;
    if (exp == 255) {
        return frac ? (uint16_t)(sign | 0x7E00u | ((frac >> 13) & 0x01FFu)) : (uint16_t)(sign | 0x7C00u);
    }
    int32_t h_exp = exp - 127 + 15;
    if (h_exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (h_exp <= 0) {
        if (h_exp < -10) return sign;
        uint32_t mant = frac | 0x800000u;
        uint32_t shift = (uint32_t)(14 - h_exp);
        uint32_t half_lsb = 1u << (shift - 1u);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t q = mant >> shift;
        if (rem > half_lsb || (rem == half_lsb && (q & 1u))) q++;
        return (uint16_t)(sign | q);
    }
    uint32_t q = frac >> 13;
    uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) q++;
    if (q == 0x400u) {
        q = 0u;
        h_exp++;
        if (h_exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)h_exp << 10) | q);
}

static void mrw_get_sc_min_k4(const uint8_t* sc, uint8_t* s_out, uint8_t* m_out) {
    for (int j = 0; j < 4; ++j) {
        s_out[j] = sc[j] & 63u;
        m_out[j] = sc[j + 4] & 63u;
    }
    for (int j = 4; j < 8; ++j) {
        s_out[j] = (uint8_t)((sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4));
        m_out[j] = (uint8_t)((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
}

int32_t marrow_fs_repack_q4k_to_g256(
    uint64_t handle, uint64_t offset, uint64_t rows, uint64_t cols, uint32_t* out_converted
) {
    MrwWriter* w = (MrwWriter*)(uintptr_t)handle;
    if (!w || !out_converted || (cols % 256u) != 0u || rows == 0u || cols == 0u) return -1;
    *out_converted = 0u;
    uint64_t nb = rows * (cols / 256u);
    const size_t chunk_blk = 4096u;
    uint8_t* inbuf = (uint8_t*)malloc(chunk_blk * 144u);
    uint8_t* qbuf = (uint8_t*)malloc(chunk_blk * 128u);
    float* scbuf = (float*)malloc(chunk_blk * 2u * sizeof(float));
    if (!inbuf || !qbuf || !scbuf) { free(inbuf); free(qbuf); free(scbuf); return -2; }

    /* Pass 1: verify uniformity across all super-blocks */
    if (mrw_seek(w->input, offset)) { free(inbuf); free(qbuf); free(scbuf); return -3; }
    for (uint64_t done = 0; done < nb; done += chunk_blk) {
        size_t take = (nb - done < chunk_blk) ? (size_t)(nb - done) : chunk_blk;
        if (fread(inbuf, 144u, take, w->input) != take) { free(inbuf); free(qbuf); free(scbuf); return -4; }
        for (size_t i = 0; i < take; ++i) {
            uint8_t s8[8], m8[8];
            mrw_get_sc_min_k4(inbuf + i * 144u + 4u, s8, m8);
            for (int j = 1; j < 8; ++j) {
                if (s8[j] != s8[0] || m8[j] != m8[0]) {
                    free(inbuf); free(qbuf); free(scbuf);
                    *out_converted = 0u;
                    return 0;
                }
            }
        }
    }

    /* Pass 2: write planar qs (128 B/blk) */
    if (mrw_seek(w->input, offset)) { free(inbuf); free(qbuf); free(scbuf); return -3; }
    for (uint64_t done = 0; done < nb; done += chunk_blk) {
        size_t take = (nb - done < chunk_blk) ? (size_t)(nb - done) : chunk_blk;
        if (fread(inbuf, 144u, take, w->input) != take) { free(inbuf); free(qbuf); free(scbuf); return -4; }
        for (size_t i = 0; i < take; ++i) {
            memcpy(qbuf + i * 128u, inbuf + i * 144u + 16u, 128u);
        }
        if (fwrite(qbuf, 128u, take, w->output) != take) { free(inbuf); free(qbuf); free(scbuf); return -5; }
    }

    /* Pass 3: write planar float2(d*sc0, dmin*m0) (8 B/blk) */
    if (mrw_seek(w->input, offset)) { free(inbuf); free(qbuf); free(scbuf); return -3; }
    for (uint64_t done = 0; done < nb; done += chunk_blk) {
        size_t take = (nb - done < chunk_blk) ? (size_t)(nb - done) : chunk_blk;
        if (fread(inbuf, 144u, take, w->input) != take) { free(inbuf); free(qbuf); free(scbuf); return -4; }
        for (size_t i = 0; i < take; ++i) {
            const uint8_t* blk = inbuf + i * 144u;
            uint16_t du, dmu;
            memcpy(&du, blk, 2u);
            memcpy(&dmu, blk + 2u, 2u);
            uint8_t s8[8], m8[8];
            mrw_get_sc_min_k4(blk + 4u, s8, m8);
            scbuf[i * 2u]      = mrw_f16_to_f32(du) * (float)s8[0];
            scbuf[i * 2u + 1u] = mrw_f16_to_f32(dmu) * (float)m8[0];
        }
        if (fwrite(scbuf, 8u, take, w->output) != take) { free(inbuf); free(qbuf); free(scbuf); return -5; }
    }

    free(inbuf);
    free(qbuf);
    free(scbuf);
    *out_converted = 1u;
    return 0;
}

/* Streams a Q4_K weight matrix into packed 1-bit sign matrix (MRW_TYPE_SIGN1B = 101):
 * bit (k & 31) of word (k >> 5) is 1 iff dequant(w[row, k]) >= 0.0f. */
int32_t marrow_fs_write_head1b_from_q4k(uint64_t handle, uint64_t offset, uint64_t rows, uint64_t cols) {
    MrwWriter* w = (MrwWriter*)(uintptr_t)handle;
    if (!w || (cols % 256u) != 0u || rows == 0u || cols == 0u) return -1;
    uint64_t nb = rows * (cols / 256u);
    const size_t chunk_blk = 4096u;
    uint8_t* inbuf = (uint8_t*)malloc(chunk_blk * 144u);
    uint32_t* outbuf = (uint32_t*)malloc(chunk_blk * 8u * sizeof(uint32_t));
    if (!inbuf || !outbuf) { free(inbuf); free(outbuf); return -2; }
    if (mrw_seek(w->input, offset)) { free(inbuf); free(outbuf); return -3; }
    for (uint64_t done = 0; done < nb; done += chunk_blk) {
        size_t take = (nb - done < chunk_blk) ? (size_t)(nb - done) : chunk_blk;
        if (fread(inbuf, 144u, take, w->input) != take) { free(inbuf); free(outbuf); return -4; }
        for (size_t i = 0; i < take; ++i) {
            const uint8_t* blk = inbuf + i * 144u;
            uint16_t du, dmu;
            memcpy(&du, blk, 2u);
            memcpy(&dmu, blk + 2u, 2u);
            float d = mrw_f16_to_f32(du);
            float dm = mrw_f16_to_f32(dmu);
            uint8_t s8[8], m8[8];
            mrw_get_sc_min_k4(blk + 4u, s8, m8);
            const uint8_t* qs = blk + 16u;
            for (int g = 0; g < 4; ++g) {
                float d0 = d * (float)s8[g * 2];
                float n0 = dm * (float)m8[g * 2];
                float d1 = d * (float)s8[g * 2 + 1];
                float n1 = dm * (float)m8[g * 2 + 1];
                uint32_t w0 = 0u, w1 = 0u;
                const uint8_t* qg = qs + g * 32;
                for (int l = 0; l < 32; ++l) {
                    uint8_t qb = qg[l];
                    if (d0 * (float)(qb & 0xFu) - n0 >= 0.0f) w0 |= (1u << l);
                    if (d1 * (float)(qb >> 4) - n1 >= 0.0f)   w1 |= (1u << l);
                }
                outbuf[i * 8u + (size_t)(g * 2)]     = w0;
                outbuf[i * 8u + (size_t)(g * 2 + 1)] = w1;
            }
        }
        if (fwrite(outbuf, 32u, take, w->output) != take) { free(inbuf); free(outbuf); return -5; }
    }
    free(inbuf);
    free(outbuf);
    return 0;
}

/* Streams BF16 (type 30) tensor to IEEE FP16 (type 1). */
int32_t marrow_fs_repack_bf16_to_f16(uint64_t handle, uint64_t offset, uint64_t numel) {
    MrwWriter* w = (MrwWriter*)(uintptr_t)handle;
    if (!w) return -1;
    const size_t chunk = 262144u;
    uint16_t* inbuf = (uint16_t*)malloc(chunk * 2u);
    uint16_t* outbuf = (uint16_t*)malloc(chunk * 2u);
    if (!inbuf || !outbuf) { free(inbuf); free(outbuf); return -2; }
    if (mrw_seek(w->input, offset)) { free(inbuf); free(outbuf); return -3; }
    for (uint64_t done = 0; done < numel; done += chunk) {
        size_t take = (numel - done < chunk) ? (size_t)(numel - done) : chunk;
        if (fread(inbuf, 2u, take, w->input) != take) { free(inbuf); free(outbuf); return -4; }
        for (size_t i = 0; i < take; ++i) {
            uint32_t bits = ((uint32_t)inbuf[i]) << 16;
            float f;
            memcpy(&f, &bits, sizeof(f));
            outbuf[i] = mrw_f32_to_f16_rne(f);
        }
        if (fwrite(outbuf, 2u, take, w->output) != take) { free(inbuf); free(outbuf); return -5; }
    }
    free(inbuf);
    free(outbuf);
    return 0;
}

int32_t marrow_fs_wclose(uint64_t handle, int32_t publish) {
    MrwWriter* w = (MrwWriter*)(uintptr_t)handle;
    if (!w) return -1;
    int ok = !ferror(w->output);
    if (fclose(w->output)) ok = 0;
    fclose(w->input);
    if (publish && ok && mrw_can_replace(w->path)) {
#ifdef _WIN32
        ok = MoveFileExA(w->temp, w->path, 1u);
#else
        ok = rename(w->temp, w->path) == 0;
#endif
    } else {
        ok = 0;
    }
    if (!ok) remove(w->temp);
    free(w->buffer);
    free(w);
    return ok || !publish ? 0 : -2;
}
#endif
