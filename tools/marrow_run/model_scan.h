/*
 * Portable local model scanner + line-buffered stdin reader for marrow_run.
 * Zero <windows.h> dependency so stream_shim.c (which embeds cuda_shim.c) compiles cleanly.
 */
#ifndef MARROW_MODEL_SCAN_H
#define MARROW_MODEL_SCAN_H

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef MS_WINCALL
#define MS_WINCALL __stdcall
#endif
typedef struct {
    uint32_t dwFileAttributes;
    uint32_t ftCreationTime[2];
    uint32_t ftLastAccessTime[2];
    uint32_t ftLastWriteTime[2];
    uint32_t nFileSizeHigh;
    uint32_t nFileSizeLow;
    uint32_t dwReserved0;
    uint32_t dwReserved1;
    char cFileName[260];
    char cAlternateFileName[14];
} MsWin32FindDataA;
#define MS_INVALID_HANDLE ((void*)(intptr_t)(-1))
#define MS_FILE_ATTR_DIR 0x10u
#ifdef __cplusplus
extern "C" {
#endif
extern void* MS_WINCALL FindFirstFileA(const char* pattern, MsWin32FindDataA* data);
extern int MS_WINCALL FindNextFileA(void* handle, MsWin32FindDataA* data);
extern int MS_WINCALL FindClose(void* handle);
#ifdef __cplusplus
}
#endif
#else
#include <dirent.h>
#include <sys/stat.h>
#endif

static int ms_ends_with_ci(const char* s, const char* suffix) {
    size_t sl = strlen(s);
    size_t fl = strlen(suffix);
    if (fl > sl) return 0;
    const char* p = s + (sl - fl);
    for (size_t i = 0; i < fl; ++i) {
        if (tolower((unsigned char)p[i]) != tolower((unsigned char)suffix[i])) return 0;
    }
    return 1;
}

static int ms_starts_with_ci(const char* s, const char* prefix) {
    size_t pl = strlen(prefix);
    for (size_t i = 0; i < pl; ++i) {
        if (!s[i]) return 0;
        if (tolower((unsigned char)s[i]) != tolower((unsigned char)prefix[i])) return 0;
    }
    return 1;
}

static uint64_t ms_file_size_path(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0u;
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    int64_t sz = _ftelli64(f);
#else
    fseeko(f, 0, SEEK_END);
    int64_t sz = (int64_t)ftello(f);
#endif
    fclose(f);
    return sz > 0 ? (uint64_t)sz : 0u;
}

static int ms_file_exists(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static void ms_strip_quant_suffix(char* name) {
    size_t len = strlen(name);
    if (len > 5 && ms_ends_with_ci(name, ".gguf")) {
        name[len - 5] = '\0';
        len -= 5;
    }
    /* Lowercase in place */
    for (size_t i = 0; i < len; ++i) name[i] = (char)tolower((unsigned char)name[i]);
    const char* tags[] = {
        "-ud-q4_k_xl", "-ud-q5_k_xl", "-ud-q6_k_xl", "-ud-q8_0",
        "-q4_k_m", "-q4_k_s", "-q4_k_xl", "-q5_k_m", "-q5_k_s",
        "-q6_k", "-q8_0", "-q4_0", "-q5_0", "-q3_k_m", "-q2_k",
        "-iq4_xs", "-iq4_nl", "-gguf", NULL
    };
    int changed = 1;
    while (changed) {
        changed = 0;
        len = strlen(name);
        for (int ti = 0; tags[ti]; ++ti) {
            size_t tl = strlen(tags[ti]);
            if (len > tl && strcmp(name + len - tl, tags[ti]) == 0) {
                name[len - tl] = '\0';
                changed = 1;
                break;
            }
        }
    }
}

static int ms_is_hex40(const char* s) {
    size_t len = strlen(s);
    if (len != 40u) return 0;
    for (size_t i = 0; i < len; ++i) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return 0;
    }
    return 1;
}

static void ms_derive_short_name(const char* path, int is_dir, char* out, size_t cap) {
    /* If path contains models--Org--Name/snapshots/, prefer Name */
    const char* mpos = strstr(path, "models--");
    if (mpos && !ms_ends_with_ci(path, ".marrow")) {
        const char* sep = strstr(mpos + 8, "--");
        if (sep) {
            const char* name_start = sep + 2;
            const char* end = name_start;
            while (*end && *end != '/' && *end != '\\') end++;
            size_t nl = (size_t)(end - name_start);
            if (nl > 0 && nl < cap) {
                memcpy(out, name_start, nl);
                out[nl] = '\0';
                ms_strip_quant_suffix(out);
                return;
            }
        }
    }
    const char* base = path;
    for (const char* p = path; *p; ++p) {
        if (*p == '/' || *p == '\\') base = p + 1;
    }
    if (is_dir && ms_is_hex40(base) && base > path + 1) {
        const char* pend = base - 1;
        const char* pstart = pend;
        while (pstart > path && *(pstart - 1) != '/' && *(pstart - 1) != '\\') pstart--;
        size_t plen = (size_t)(pend - pstart);
        if (plen > 0 && plen < cap) {
            memcpy(out, pstart, plen);
            out[plen] = '\0';
            const char* dbl = strstr(out, "--");
            if (dbl && dbl[2]) {
                memmove(out, dbl + 2, strlen(dbl + 2) + 1);
            }
            ms_strip_quant_suffix(out);
            return;
        }
    }
    if (!base[0] && is_dir) base = "model";
    snprintf(out, cap, "%s", base);
    ms_strip_quant_suffix(out);
}

typedef struct {
    uint8_t* dst;
    uint64_t cap;
    uint64_t pos;
    int seen_count;
    char seen[128][512];
} MsScanBuf;

static int ms_already_seen(MsScanBuf* sb, const char* path) {
    for (int i = 0; i < sb->seen_count; ++i) {
        if (strcmp(sb->seen[i], path) == 0) return 1;
    }
    if (sb->seen_count < 128) {
        snprintf(sb->seen[sb->seen_count], sizeof(sb->seen[0]), "%s", path);
        sb->seen_count++;
    }
    return 0;
}

static void ms_emit(MsScanBuf* sb, const char* fmt_kind, uint64_t bytes, const char* path, int is_dir) {
    if (ms_already_seen(sb, path)) return;
    char short_name[256];
    ms_derive_short_name(path, is_dir, short_name, sizeof(short_name));
    char line[2048];
    int n = snprintf(line, sizeof(line), "%s\t%s\t%llu\t%s\n", short_name, fmt_kind, (unsigned long long)bytes, path);
    if (n <= 0 || (size_t)n >= sizeof(line)) return;
    if (sb->pos + (uint64_t)n < sb->cap) {
        memcpy(sb->dst + sb->pos, line, (size_t)n);
        sb->pos += (uint64_t)n;
    }
}

static int ms_contains_ci(const char* hay, const char* needle) {
    if (!hay || !needle || !needle[0]) return 0;
    size_t nlen = strlen(needle), hlen = strlen(hay);
    if (nlen > hlen) return 0;
    for (size_t i = 0; i <= hlen - nlen; ++i) {
        size_t j = 0;
        for (; j < nlen; ++j) {
            char a = hay[i + j], b = needle[j];
            if (a >= 'A' && a <= 'Z') a = (char)(a + 32);
            if (b >= 'A' && b <= 'Z') b = (char)(b + 32);
            if (a != b) break;
        }
        if (j == nlen) return 1;
    }
    return 0;
}

static uint64_t ms_sum_safetensors_dir(const char* dir) {
    uint64_t total = 0;
#ifdef _WIN32
    char pattern[1024];
    snprintf(pattern, sizeof(pattern), "%s\\*.safetensors", dir);
    MsWin32FindDataA fd;
    void* h = FindFirstFileA(pattern, &fd);
    if (h == MS_INVALID_HANDLE) return 0;
    do {
        if (fd.dwFileAttributes & MS_FILE_ATTR_DIR) continue;
        total += ((uint64_t)fd.nFileSizeHigh << 32) | (uint64_t)fd.nFileSizeLow;
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR* dp = opendir(dir);
    if (!dp) return 0;
    struct dirent* ent;
    while ((ent = readdir(dp)) != NULL) {
        const char* name = ent->d_name;
        if (!ms_ends_with_ci(name, ".safetensors")) continue;
        char child[1024];
        snprintf(child, sizeof(child), "%s/%s", dir, name);
        struct stat st;
        if (stat(child, &st) == 0 && S_ISREG(st.st_mode)) {
            total += (uint64_t)st.st_size;
        }
    }
    closedir(dp);
#endif
    return total;
}

static void ms_scan_dir(MsScanBuf* sb, const char* dir, int depth, int max_depth) {
    if (!dir || !dir[0] || depth > max_depth) return;
    char st_path[1024], idx_path[1024], cfg_path[1024];
    snprintf(st_path, sizeof(st_path), "%s/model.safetensors", dir);
    snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", dir);
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", dir);
    if (ms_file_exists(cfg_path)) {
        if (ms_file_exists(st_path)) {
            uint64_t sz = ms_file_size_path(st_path);
            if (sz > 1048576u) {
                ms_emit(sb, "hf", sz, dir, 1);
                return;
            }
        }
        if (ms_file_exists(idx_path)) {
            uint64_t sz = ms_sum_safetensors_dir(dir);
            if (sz == 0) sz = ms_file_size_path(idx_path);
            ms_emit(sb, "hf", sz, dir, 1);
            return;
        }
    }
#ifdef _WIN32
    char pattern[1024];
    snprintf(pattern, sizeof(pattern), "%s\\*", dir);
    MsWin32FindDataA fd;
    void* h = FindFirstFileA(pattern, &fd);
    if (h == MS_INVALID_HANDLE) return;
    do {
        const char* name = fd.cFileName;
        if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;
        if (strcmp(name, ".no_exist") == 0 || strcmp(name, "blobs") == 0 ||
            strcmp(name, "refs") == 0 || strcmp(name, "__pycache__") == 0) continue;
        char child[1024];
        snprintf(child, sizeof(child), "%s\\%s", dir, name);
        if (fd.dwFileAttributes & MS_FILE_ATTR_DIR) {
            if (depth < max_depth) ms_scan_dir(sb, child, depth + 1, max_depth);
        } else if (ms_ends_with_ci(name, ".marrow")) {
            uint64_t sz = ((uint64_t)fd.nFileSizeHigh << 32) | (uint64_t)fd.nFileSizeLow;
            if (sz >= 4096u) ms_emit(sb, "mrw1", sz, child, 0);
        } else if (ms_ends_with_ci(name, ".gguf") && !ms_starts_with_ci(name, "mmproj-") && !ms_contains_ci(name, "-mmproj")) {
            uint64_t sz = ((uint64_t)fd.nFileSizeHigh << 32) | (uint64_t)fd.nFileSizeLow;
            if (sz > 1048576u) ms_emit(sb, "gguf", sz, child, 0);
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR* dp = opendir(dir);
    if (!dp) return;
    struct dirent* ent;
    while ((ent = readdir(dp)) != NULL) {
        const char* name = ent->d_name;
        if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;
        if (strcmp(name, ".no_exist") == 0 || strcmp(name, "blobs") == 0 ||
            strcmp(name, "refs") == 0 || strcmp(name, "__pycache__") == 0) continue;
        char child[1024];
        snprintf(child, sizeof(child), "%s/%s", dir, name);
        struct stat st;
        if (stat(child, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            if (depth < max_depth) ms_scan_dir(sb, child, depth + 1, max_depth);
        } else if (S_ISREG(st.st_mode) && ms_ends_with_ci(name, ".marrow")) {
            if (st.st_size >= 4096) ms_emit(sb, "mrw1", (uint64_t)st.st_size, child, 0);
        } else if (S_ISREG(st.st_mode) && ms_ends_with_ci(name, ".gguf") && !ms_starts_with_ci(name, "mmproj-") && !ms_contains_ci(name, "-mmproj")) {
            if ((uint64_t)st.st_size > 1048576u) ms_emit(sb, "gguf", (uint64_t)st.st_size, child, 0);
        }
    }
    closedir(dp);
#endif
}

int32_t marrow_fs_scan_models(uint8_t* dst, uint64_t cap, uint64_t* out_len) {
    if (out_len) *out_len = 0u;
    if (!dst || cap == 0u) return -1;
    MsScanBuf sb;
    memset(&sb, 0, sizeof(sb));
    sb.dst = dst;
    sb.cap = cap;
    const char* env_dir = getenv("MARROW_MODEL_DIR");
    if (env_dir && env_dir[0]) ms_scan_dir(&sb, env_dir, 0, 4);
    const char* cache_roots[] = {getenv("MARROW_CACHE_DIR"), getenv("HF_HOME")};
    for (size_t i = 0; i < sizeof(cache_roots) / sizeof(cache_roots[0]); ++i) {
        const char* base = cache_roots[i];
        if (!base || !base[0]) continue;
        char hub[1024];
        int n = snprintf(hub, sizeof(hub), "%s/hub", base);
        if (n > 0 && (size_t)n < sizeof(hub)) ms_scan_dir(&sb, hub, 0, 3);
    }
    const char* home = getenv("USERPROFILE");
    if (!home || !home[0]) home = getenv("HOME");
    if (home && home[0]) {
        char p[1024];
#ifdef _WIN32
        snprintf(p, sizeof(p), "%s\\.cache\\models", home);
        ms_scan_dir(&sb, p, 0, 4);
        snprintf(p, sizeof(p), "%s\\.cache\\marrow_hf", home);
        ms_scan_dir(&sb, p, 0, 3);
        snprintf(p, sizeof(p), "%s\\.cache\\huggingface\\hub", home);
        ms_scan_dir(&sb, p, 0, 3);
#else
        snprintf(p, sizeof(p), "%s/.cache/models", home);
        ms_scan_dir(&sb, p, 0, 4);
        snprintf(p, sizeof(p), "%s/.cache/marrow_hf", home);
        ms_scan_dir(&sb, p, 0, 3);
        snprintf(p, sizeof(p), "%s/.cache/huggingface/hub", home);
        ms_scan_dir(&sb, p, 0, 3);
#endif
    }
    if (out_len) *out_len = sb.pos;
    return 0;
}

int32_t marrow_fs_read_line(uint8_t* dst, uint64_t cap, uint64_t* out_len) {
    if (out_len) *out_len = 0u;
    if (!dst || cap < 2u) return -1;
    if (!fgets((char*)dst, (int)(cap < 65536u ? cap : 65535u), stdin)) return 0;
    size_t len = strlen((const char*)dst);
    while (len > 0 && (dst[len - 1] == '\n' || dst[len - 1] == '\r')) len--;
    if (out_len) *out_len = (uint64_t)len;
    return 1;
}

#endif /* MARROW_MODEL_SCAN_H */
