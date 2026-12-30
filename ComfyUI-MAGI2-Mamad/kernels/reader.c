// Many direct reads at once, without Python's lock, for Linux (reader.so) and Windows (reader.dll). Built by kernels/build.sh, or on Linux by the pack
// itself with gcc if the ready library does not load. Without either, system.py reads with Python threads.
// A fixed crew of threads works through the pieces of one job (one head) after the other. When the last pieces of a job are on their way, the
// free threads already start on the next one, so the SSD always has a full queue. The crew sleeps between clips and lives as long as the program.
// Of all jobs together, no more pieces are read at once than the job at the front allows.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <windows.h>
#define API __declspec(dllexport)
static SRWLOCK lock = SRWLOCK_INIT;
static CONDITION_VARIABLE more = CONDITION_VARIABLE_INIT, finished = CONDITION_VARIABLE_INIT;
#define LOCK() AcquireSRWLockExclusive(&lock)
#define UNLOCK() ReleaseSRWLockExclusive(&lock)
#define WAIT(c) SleepConditionVariableSRW(&c, &lock, INFINITE, 0)
#define WAKE(c) WakeAllConditionVariable(&c)
typedef HANDLE own;                                                         // each thread's event
#define OWN() CreateEventW(0, TRUE, FALSE, 0)
// The files are open for overlapped reads: with an ordinary handle Windows would do one read after the other. Handles have 32 bits that count.
static int64_t get(int fd, void *to, int64_t size, int64_t at, own event) {
    HANDLE file = (HANDLE)(intptr_t)fd;
    OVERLAPPED o = {0};
    DWORD got = 0;
    o.Offset = (DWORD)at; o.OffsetHigh = (DWORD)(at >> 32); o.hEvent = event;
    if (!ReadFile(file, to, size > 1 << 30 ? 1 << 30 : (DWORD)size, 0, &o) && GetLastError() != ERROR_IO_PENDING) return -1;
    return GetOverlappedResult(file, &o, &got, TRUE) ? (int64_t)got : -1;
}
#else
#include <pthread.h>
#include <unistd.h>
#define API
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t more = PTHREAD_COND_INITIALIZER, finished = PTHREAD_COND_INITIALIZER;
#define LOCK() pthread_mutex_lock(&lock)
#define UNLOCK() pthread_mutex_unlock(&lock)
#define WAIT(c) pthread_cond_wait(&c, &lock)
#define WAKE(c) pthread_cond_broadcast(&c)
typedef int own;
#define OWN() 0
static int64_t get(int fd, void *to, int64_t size, int64_t at, own unused) { return pread(fd, to, size, at); }
#endif
typedef struct job { const int *fds; long n, next, left; int most; const int64_t *at, *size; char *const *to; int bad; struct job *after; } job;
static job *first, *last;
static int crew, busy;
static void work(void) {
    own mine = OWN();
    LOCK();
    for (;;) {
        while (!first || busy >= first->most) WAIT(more);
        job *j = first;
        long i = j->next++;
        busy++;
        if (j->next == j->n) {
            first = j->after;
            if (!first) last = 0;
            else if (first->most > j->most) WAKE(more);                     // those that the old limit held back
        }
        UNLOCK();
        int bad = 0;
        for (int64_t done = 0; done < j->size[i];) {
            // the experts may be in several files: the number of the file stands above the 40 bits of the place in it
            int64_t got = get(j->fds[j->at[i] >> 40], j->to[i] + done, j->size[i] - done, (j->at[i] & ((1ll << 40) - 1)) + done, mine);
            if (got <= 0) { bad = 1; break; }
            done += got;
        }
        LOCK();
        busy--;
        j->bad |= bad;
        if (--j->left == 0) WAKE(finished);
    }
}
#ifdef _WIN32
static DWORD WINAPI enter(void *unused) { work(); return 0; }
static int hire(void) {
    HANDLE t = CreateThread(0, 1 << 16, enter, 0, STACK_SIZE_PARAM_IS_A_RESERVATION, 0);
    if (t) CloseHandle(t);
    return t != 0;
}
#else
static void *enter(void *unused) { work(); return 0; }
static int hire(void) {
    pthread_t t;
    if (pthread_create(&t, 0, enter, 0)) return 0;
    pthread_detach(t);
    return 1;
}
#endif
// The four lists and the memory must stay alive until wait_for() returns. Returns 0 if there is nothing to do, and -1 if it could not start.
// threads: how many read at the same time, at least 1.
API void *submit(const int *fds, long n, const int64_t *at, const int64_t *size, char *const *to, int threads) {
    if (!n) return 0;
    job *j = calloc(1, sizeof(job));
    if (!j) return (void *)-1;
    j->fds = fds; j->n = j->left = n; j->at = at; j->size = size; j->to = to; j->most = threads < 1 ? 1 : threads;
    LOCK();
    while (crew < j->most && hire()) crew++;
    if (!crew) { UNLOCK(); free(j); return (void *)-1; }
    if (last) last->after = j; else first = j;
    last = j;
    WAKE(more);
    UNLOCK();
    return j;
}
// Once per job. 0 if every piece was read.
API int wait_for(void *p) {
    job *j = p;
    if (!j) return 0;
    if (p == (void *)-1) return 1;
    LOCK();
    while (j->left) WAIT(finished);
    int bad = j->bad;
    UNLOCK();
    free(j);
    return bad;
}
