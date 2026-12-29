/* Terminal capabilities belong to the opt-in runner. Keep stdout for data. */
#ifndef MARROW_TRAIN_TERMINAL_H
#define MARROW_TRAIN_TERMINAL_H
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#include <conio.h>
/* Avoid conflicts with the CUDA loader's Windows declarations. */
struct marrow_screen {
    short width, height, x, y;
    unsigned short attrs;
    short left, top, right, bottom, max_width, max_height;
};
extern int __stdcall GetConsoleScreenBufferInfo(void*, struct marrow_screen*);
extern int __stdcall GetConsoleMode(void*, unsigned long*);
extern int __stdcall SetConsoleMode(void*, unsigned long);
extern int __stdcall MultiByteToWideChar(unsigned int, unsigned long, const char*, int, wchar_t*, int);
extern int __stdcall WriteConsoleW(void*, const void*, unsigned long, unsigned long*, void*);
static void *marrow_train_console(void) { return (void*)_get_osfhandle(_fileno(stderr)); }
#else
#include <unistd.h>
#include <termios.h>
#include <sys/ioctl.h>
#endif

int32_t marrow_run_train_tty(int32_t input) {
    FILE *stream = input == 2 ? stdout : input ? stdin : stderr;
#ifdef _WIN32
    unsigned long mode;
    return GetConsoleMode((void*)_get_osfhandle(_fileno(stream)), &mode) != 0;
#else
    return isatty(fileno(stream)) ? 1 : 0;
#endif
}

int32_t marrow_run_train_columns(void) {
#ifdef _WIN32
    struct marrow_screen window;
    if (GetConsoleScreenBufferInfo(marrow_train_console(), &window)) return window.right - window.left + 1;
#else
    struct winsize window;
    if (!ioctl(STDERR_FILENO, TIOCGWINSZ, &window) && window.ws_col) return window.ws_col;
#endif
    return 80;
}

int32_t marrow_run_train_light(void) {
    const char *theme = getenv("COLORFGBG");
    if (theme) {
        const char *bg = strrchr(theme, ';');
        if (bg) return !strcmp(bg, ";7") || !strcmp(bg, ";15");
    }
#ifdef _WIN32
    struct marrow_screen window;
    if (GetConsoleScreenBufferInfo(marrow_train_console(), &window)) return (window.attrs & 0x70) == 0x70;
#endif
    return 0;
}

int32_t marrow_run_train_color(void) {
    const char *term = getenv("TERM");
    if (!marrow_run_train_tty(0) || getenv("NO_COLOR") || (term && !strcmp(term, "dumb"))) return 0;
#ifdef _WIN32
    unsigned long mode;
    void *h = marrow_train_console();
    if (!GetConsoleMode(h, &mode)) return 0;
    if (!(mode & 4)) {
        if (!SetConsoleMode(h, mode | 4)) return 0;
        SetConsoleMode(h, mode);
    }
#endif
    return 1;
}

/* Blocking reads only occur while paused. Never leave raw mode set between updates. */
int32_t marrow_run_train_key(int32_t wait) {
    int ch = 0;
#ifdef _WIN32
    if (!wait && !_kbhit()) return 0;
    ch = _getch();
    if (ch == 0 || ch == 224) {
        (void)_getch();
        return 0;
    }
#else
    struct termios original;
    if (tcgetattr(STDIN_FILENO, &original)) return -1;
    struct termios keyed = original;
    keyed.c_lflag &= ~(ICANON | ECHO);
    keyed.c_cc[VMIN] = 0;
    keyed.c_cc[VTIME] = wait ? 2 : 0;
    if (tcsetattr(STDIN_FILENO, TCSANOW, &keyed)) return -1;
    unsigned char input = 0;
    ssize_t n = read(STDIN_FILENO, &input, 1);
    if (tcsetattr(STDIN_FILENO, TCSANOW, &original) || n < 0) return -1;
    if (n == 0) return 0;
    ch = input;
#endif
    if (ch == 'p' || ch == 'P') return 1;
    if (ch == 's' || ch == 'S') return 2;
    if (ch == 'q' || ch == 'Q') return 3;
    return 0;
}

void marrow_run_train_draw(const uint8_t *text, uint64_t len, int32_t live) {
    static size_t previous = 0;
#ifdef _WIN32
    void *h = marrow_train_console();
    unsigned long mode, n;
    if (len < 4096 && GetConsoleMode(h, &mode)) {
        wchar_t buf[4096];
        int size = MultiByteToWideChar(65001, 0, (const char*)text, (int)len, buf, 4096);
        int vt = marrow_run_train_color() && ((mode & 4) || SetConsoleMode(h, mode | 4));
        if (live) WriteConsoleW(h, vt ? L"\r\033[2K" : L"\r", vt ? 5 : 1, &n, NULL);
        if (size) WriteConsoleW(h, buf, (unsigned long)size, &n, NULL);
        if (!vt && live) {
            for (size_t i = (size_t)size; i < previous; ++i) WriteConsoleW(h, L" ", 1, &n, NULL);
        }
        previous = live == 1 && !vt ? (size_t)size : 0;
        if (live != 1) WriteConsoleW(h, L"\r\n", 2, &n, NULL);
        if (vt && !(mode & 4)) SetConsoleMode(h, mode);
        return;
    }
#endif
    if (live) fputc('\r', stderr);
    if (live && marrow_run_train_color()) {
        fputs("\033[2K", stderr);
        previous = 0;
    }
    if (len) fwrite(text, 1, (size_t)len, stderr);
    for (size_t i = (size_t)len; i < previous; ++i) fputc(' ', stderr);
    if (live == 1) previous = (size_t)len;
    else {
        fputc('\n', stderr);
        previous = 0;
    }
    fflush(stderr);
}
#endif
