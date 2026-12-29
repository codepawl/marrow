/* Preserve Windows quoting and Ctrl keys without a cmd.exe or shell round trip. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <wchar.h>
#include "launch_config.h"

int wmain(void) {
    static wchar_t bin[32768];
    static wchar_t command[32768];
    DWORD count = GetModuleFileNameW(NULL, bin, 32768);
    if (!count || count >= 32768) return 1;
    wchar_t *slash = wcsrchr(bin, L'\\');
    if (!slash) return 1;
    *slash = 0;
    if (!SetEnvironmentVariableW(L"MARROW_BIN_DIR", bin)) return 1;
    /* uv otherwise logs "no project was found" even for successful JSON calls. */
    wchar_t log[16];
    DWORD n = GetEnvironmentVariableW(L"RUST_LOG", log, 16);
    if (!n || (n < 16 && !wcscmp(log, L"warn"))) {
        SetEnvironmentVariableW(L"RUST_LOG", L"error");
    }
    const wchar_t *tail = GetCommandLineW();
    int quoted = 0;
    while (*tail && (quoted || (*tail != L' ' && *tail != L'\t'))) {
        if (*tail == L'"') quoted = !quoted;
        ++tail;
    }
    if (swprintf(command, 32768, L"\"%ls\" %ls -I -B \"%ls\"%ls",
                 program, options, script, tail) < 0) return 2;

    STARTUPINFOW si = {0};
    PROCESS_INFORMATION proc = {0};
    si.cb = sizeof(si);
    if (!CreateProcessW(program, command, NULL, NULL, TRUE, 0, NULL, NULL, &si, &proc)) {
        fwprintf(stderr, L"Cannot start %ls. Rebuild the Marrow development launcher.\n", program);
        return 1;
    }
    CloseHandle(proc.hThread);
    DWORD code = 1;
    WaitForSingleObject(proc.hProcess, INFINITE);
    GetExitCodeProcess(proc.hProcess, &code);
    CloseHandle(proc.hProcess);
    return (int)code;
}
