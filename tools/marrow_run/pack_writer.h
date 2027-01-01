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
