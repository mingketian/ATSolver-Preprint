#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define AUTOPCG_LAUNCHER_SCHEMA "autopcg-native-resource-launcher-identity-v2"
#define AUTOPCG_LAUNCHER_VERSION "2"

static volatile sig_atomic_t cancel_slurm_step_target = 0;

static void request_slurm_step_target_cancel(int signal_number)
{
    (void)signal_number;
    cancel_slurm_step_target = 1;
}

static void fail(const char *message)
{
    (void)dprintf(STDERR_FILENO,
                  "AUTOPCG_RESOURCE_LAUNCHER_ERROR=%s errno=%d\n",
                  message,
                  errno);
    _exit(127);
}

static int parse_fd(const char *text)
{
    char *end = NULL;
    long value;

    if (text == NULL || text[0] == '\0') {
        return -1;
    }
    errno = 0;
    value = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < 3 ||
        value > 1024L * 1024L) {
        return -1;
    }
    return (int)value;
}

static void wait_for_launch(int fd)
{
    unsigned char byte = 0U;
    ssize_t count;

    do {
        count = read(fd, &byte, 1U);
    } while (count < 0 && errno == EINTR);
    if (count != 1 || byte != (unsigned char)'L') {
        fail("invalid_launch_gate");
    }
    if (close(fd) != 0) {
        fail("close_launch_gate");
    }
}

static int open_fifo(const char *path, int flags, const char *label)
{
    struct stat info;
    int fd;

    if (path == NULL || path[0] != '/' || lstat(path, &info) != 0 ||
        !S_ISFIFO(info.st_mode) || (info.st_mode & 0777) != 0600) {
        errno = EINVAL;
        fail(label);
    }
    fd = open(path, flags | O_CLOEXEC);
    if (fd < 0) {
        fail(label);
    }
    return fd;
}

static void write_all(int fd, const char *data, size_t size, const char *label)
{
    size_t offset = 0U;

    while (offset < size) {
        ssize_t count = write(fd, data + offset, size - offset);
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            fail(label);
        }
        offset += (size_t)count;
    }
}

static void read_self_cgroup(char *buffer, size_t capacity)
{
    FILE *stream;
    char line[4096];

    stream = fopen("/proc/self/cgroup", "r");
    if (stream == NULL) {
        fail("open_self_cgroup");
    }
    while (fgets(line, sizeof(line), stream) != NULL) {
        if (strncmp(line, "0::", 3U) == 0) {
            size_t length = strcspn(line + 3, "\r\n");
            if (length == 0U || length + 1U > capacity || line[3] != '/') {
                (void)fclose(stream);
                errno = EINVAL;
                fail("parse_self_cgroup");
            }
            (void)memcpy(buffer, line + 3, length);
            buffer[length] = '\0';
            if (fclose(stream) != 0) {
                fail("close_self_cgroup");
            }
            return;
        }
    }
    (void)fclose(stream);
    errno = ENOENT;
    fail("missing_self_cgroup");
}

static void write_receipt(const char *path, const char *payload, const char *label)
{
    int fd;
    struct stat info;
    char temporary_path[8192];
    int written;

    if (path == NULL || path[0] != '/') {
        errno = EINVAL;
        fail(label);
    }
    written = snprintf(temporary_path, sizeof(temporary_path), "%s.tmp.%ld",
                       path, (long)getpid());
    if (written < 0 || (size_t)written >= sizeof(temporary_path)) {
        errno = ENAMETOOLONG;
        fail(label);
    }
    fd = open(temporary_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        fail(label);
    }
    if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) ||
        (info.st_mode & 0777) != 0600) {
        (void)close(fd);
        errno = EINVAL;
        fail(label);
    }
    write_all(fd, payload, strlen(payload), label);
    if (fsync(fd) != 0 || close(fd) != 0) {
        fail(label);
    }
    /* Publish only after the complete payload is durable.  link(2) also
       preserves the former O_EXCL contract for the final receipt path. */
    if (link(temporary_path, path) != 0) {
        (void)unlink(temporary_path);
        fail(label);
    }
    if (unlink(temporary_path) != 0) {
        fail(label);
    }
}

static unsigned long long read_counter(const char *path, const char *label)
{
    FILE *stream;
    unsigned long long value;
    char trailing;

    stream = fopen(path, "r");
    if (stream == NULL) {
        fail(label);
    }
    if (fscanf(stream, "%llu%c", &value, &trailing) != 2 || trailing != '\n') {
        (void)fclose(stream);
        errno = EINVAL;
        fail(label);
    }
    if (fclose(stream) != 0) {
        fail(label);
    }
    return value;
}

static unsigned long long read_keyed_counter(const char *path, const char *key,
                                             const char *label)
{
    FILE *stream;
    char observed[128];
    unsigned long long value;

    stream = fopen(path, "r");
    if (stream == NULL) {
        fail(label);
    }
    while (fscanf(stream, "%127s %llu", observed, &value) == 2) {
        if (strcmp(observed, key) == 0) {
            if (fclose(stream) != 0) {
                fail(label);
            }
            return value;
        }
    }
    (void)fclose(stream);
    errno = ENOENT;
    fail(label);
    return 0U;
}

static void find_finite_scope(const char *relative, char *scope, size_t capacity,
                              unsigned long long *memory_max)
{
    char candidate[8192];
    char limit_path[8448];
    int written;

    written = snprintf(candidate, sizeof(candidate), "/sys/fs/cgroup%s", relative);
    if (written < 0 || (size_t)written >= sizeof(candidate)) {
        errno = ENAMETOOLONG;
        fail("cgroup_scope_path");
    }
    for (;;) {
        FILE *stream;
        char value[128];
        char *slash;

        written = snprintf(limit_path, sizeof(limit_path), "%s/memory.max", candidate);
        if (written < 0 || (size_t)written >= sizeof(limit_path)) {
            errno = ENAMETOOLONG;
            fail("cgroup_memory_max_path");
        }
        stream = fopen(limit_path, "r");
        if (stream != NULL) {
            if (fgets(value, sizeof(value), stream) != NULL &&
                strncmp(value, "max", 3U) != 0) {
                char *end = NULL;
                unsigned long long parsed;
                errno = 0;
                parsed = strtoull(value, &end, 10);
                if (errno == 0 && end != value && (*end == '\n' || *end == '\0') &&
                    parsed > 0U) {
                    if (strlen(candidate) + 1U > capacity) {
                        (void)fclose(stream);
                        errno = ENAMETOOLONG;
                        fail("cgroup_scope_path");
                    }
                    (void)strcpy(scope, candidate);
                    *memory_max = parsed;
                    if (fclose(stream) != 0) {
                        fail("close_cgroup_memory_max");
                    }
                    return;
                }
            }
            (void)fclose(stream);
        }
        if (strcmp(candidate, "/sys/fs/cgroup") == 0) {
            break;
        }
        slash = strrchr(candidate, '/');
        if (slash == NULL || slash == candidate) {
            break;
        }
        *slash = '\0';
    }
    errno = ENOENT;
    fail("finite_cgroup_scope");
}

static int supervise_slurm_step(int argc, char **argv)
{
    const int mapped_command_fd = 100;
    const int mapped_event_fd = 101;
    const int mapped_start_fd = 102;
    const char *startup_receipt;
    const char *final_receipt;
    const char *attach_gate;
    const char *command_fifo;
    const char *event_fifo;
    const char *start_fifo;
    int command_fd;
    int event_fd;
    int start_fd;
    int attach_fd;
    int private_gate[2];
    pid_t child;
    pid_t target_pid;
    char relative[4096];
    char scope[8192];
    unsigned long long memory_max = 0U;
    char payload[24576];
    int status;
    int code;
    int written;

    if (argc < 16 || strcmp(argv[2], "--startup-receipt") != 0 ||
        strcmp(argv[4], "--final-receipt") != 0 ||
        strcmp(argv[6], "--attach-gate") != 0 ||
        strcmp(argv[8], "--command-fifo") != 0 ||
        strcmp(argv[10], "--event-fifo") != 0 ||
        strcmp(argv[12], "--start-gate-fifo") != 0 ||
        strcmp(argv[14], "--") != 0 || argv[15] == NULL || argv[15][0] == '\0') {
        errno = EINVAL;
        fail("slurm_step_usage");
    }
    startup_receipt = argv[3];
    final_receipt = argv[5];
    attach_gate = argv[7];
    command_fifo = argv[9];
    event_fifo = argv[11];
    start_fifo = argv[13];

    command_fd = open_fifo(command_fifo, O_RDWR, "open_command_fifo");
    event_fd = open_fifo(event_fifo, O_RDWR, "open_event_fifo");
    start_fd = open_fifo(start_fifo, O_RDWR, "open_start_gate_fifo");
    attach_fd = open_fifo(attach_gate, O_RDWR, "open_attach_gate_fifo");
    if (pipe(private_gate) != 0) {
        fail("create_private_launch_gate");
    }
    child = fork();
    if (child < 0) {
        fail("fork_target");
    }
    if (child == 0) {
        unsigned char byte = 0U;
        ssize_t count;
        pid_t supervisor_pid = getppid();
        sigset_t empty_mask;

        (void)close(private_gate[1]);
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || supervisor_pid <= 1 ||
            getppid() != supervisor_pid) {
            fail("supervisor_death_signal");
        }
        do {
            count = read(private_gate[0], &byte, 1U);
        } while (count < 0 && errno == EINTR);
        if (count != 1 || byte != (unsigned char)'L') {
            fail("invalid_private_launch_gate");
        }
        (void)close(private_gate[0]);
        (void)close(attach_fd);
        if (dup2(command_fd, mapped_command_fd) < 0 ||
            dup2(event_fd, mapped_event_fd) < 0 ||
            dup2(start_fd, mapped_start_fd) < 0) {
            fail("map_worker_fifos");
        }
        (void)close(command_fd);
        (void)close(event_fd);
        (void)close(start_fd);
        if (fcntl(mapped_command_fd, F_SETFD, 0) != 0 ||
            fcntl(mapped_event_fd, F_SETFD, 0) != 0 ||
            fcntl(mapped_start_fd, F_SETFD, 0) != 0) {
            fail("clear_worker_fifo_cloexec");
        }
        if (sigemptyset(&empty_mask) != 0 ||
            sigprocmask(SIG_SETMASK, &empty_mask, NULL) != 0) {
            fail("signal_mask");
        }
        execvp(argv[15], &argv[15]);
        fail("exec_slurm_step_target");
    }
    target_pid = child;
    {
        struct sigaction cancel_action;

        (void)memset(&cancel_action, 0, sizeof(cancel_action));
        cancel_action.sa_handler = request_slurm_step_target_cancel;
        if (sigemptyset(&cancel_action.sa_mask) != 0 ||
            sigaction(SIGUSR1, &cancel_action, NULL) != 0) {
            fail("install_slurm_step_cancel_handler");
        }
    }
    (void)close(private_gate[0]);
    (void)close(command_fd);
    (void)close(event_fd);
    (void)close(start_fd);
    read_self_cgroup(relative, sizeof(relative));
    find_finite_scope(relative, scope, sizeof(scope), &memory_max);
    written = snprintf(payload, sizeof(payload),
                       "schema=autopcg-slurm-step-startup-v1\n"
                       "supervisor_pid=%ld\nworker_pid=%ld\n"
                       "scope=%s\nmemory_max=%llu\n",
                       (long)getpid(), (long)child, scope, memory_max);
    if (written < 0 || (size_t)written >= sizeof(payload)) {
        errno = EOVERFLOW;
        fail("format_startup_receipt");
    }
    write_receipt(startup_receipt, payload, "write_startup_receipt");
    wait_for_launch(attach_fd);
    write_all(private_gate[1], "L", 1U, "release_private_launch_gate");
    (void)close(private_gate[1]);
    for (;;) {
        pid_t waited;

        if (cancel_slurm_step_target &&
            kill(target_pid, SIGKILL) != 0 && errno != ESRCH) {
            fail("cancel_slurm_step_target");
        }
        waited = waitpid(target_pid, &status, 0);
        if (waited == target_pid) {
            break;
        }
        if (waited < 0 && errno == EINTR) {
            continue;
        }
        fail("wait_slurm_step_target");
    }
    if (WIFEXITED(status)) {
        code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        code = 128 + WTERMSIG(status);
    } else {
        code = 127;
    }
    {
        char current_path[8448];
        char peak_path[8448];
        char memory_events_path[8448];
        char pids_events_path[8448];
        unsigned long long current;
        unsigned long long peak;
        unsigned long long event_max;
        unsigned long long event_oom;
        unsigned long long event_oom_kill;
        unsigned long long event_oom_group_kill;
        unsigned long long event_pids_max;

        written = snprintf(
            current_path, sizeof(current_path), "%s/memory.current", scope
        );
        if (written < 0 || (size_t)written >= sizeof(current_path)) {
            errno = EOVERFLOW;
            fail("format_final_counter_path");
        }
        written = snprintf(peak_path, sizeof(peak_path), "%s/memory.peak", scope);
        if (written < 0 || (size_t)written >= sizeof(peak_path)) {
            errno = EOVERFLOW;
            fail("format_final_counter_path");
        }
        written = snprintf(
            memory_events_path, sizeof(memory_events_path),
            "%s/memory.events", scope
        );
        if (written < 0 || (size_t)written >= sizeof(memory_events_path)) {
            errno = EOVERFLOW;
            fail("format_final_counter_path");
        }
        written = snprintf(
            pids_events_path, sizeof(pids_events_path), "%s/pids.events", scope
        );
        if (written < 0 || (size_t)written >= sizeof(pids_events_path)) {
            errno = EOVERFLOW;
            fail("format_final_counter_path");
        }
        current = read_counter(current_path, "read_final_memory_current");
        peak = read_counter(peak_path, "read_final_memory_peak");
        event_max = read_keyed_counter(memory_events_path, "max",
                                       "read_final_memory_events_max");
        event_oom = read_keyed_counter(memory_events_path, "oom",
                                       "read_final_memory_events_oom");
        event_oom_kill = read_keyed_counter(memory_events_path, "oom_kill",
                                            "read_final_memory_events_oom_kill");
        event_oom_group_kill = read_keyed_counter(
            memory_events_path, "oom_group_kill",
            "read_final_memory_events_oom_group_kill");
        /* The pids controller is optional on some Slurm cgroup-v2 hosts.
           Python validated that pids.current and pids.events are either both
           present or both absent before releasing the worker. */
        if (access(pids_events_path, R_OK) == 0) {
            event_pids_max = read_keyed_counter(
                pids_events_path, "max", "read_final_pids_events_max");
        } else if (errno == ENOENT) {
            event_pids_max = 0U;
        } else {
            fail("read_final_pids_events_max");
        }
        written = snprintf(payload, sizeof(payload),
                           "schema=autopcg-slurm-step-final-v1\n"
                           "worker_pid=%ld\nreturncode=%d\n"
                           "scope=%s\nmemory_max=%llu\n"
                           "memory_current=%llu\nmemory_peak=%llu\n"
                           "process_count=0\nevent_max=%llu\nevent_oom=%llu\n"
                           "event_oom_kill=%llu\nevent_oom_group_kill=%llu\n"
                           "event_pids_max=%llu\n",
                           (long)target_pid, code, scope, memory_max, current, peak,
                           event_max, event_oom, event_oom_kill,
                           event_oom_group_kill, event_pids_max);
        if (written < 0 || (size_t)written >= sizeof(payload)) {
            errno = EOVERFLOW;
            fail("format_final_receipt");
        }
    }
    write_receipt(final_receipt, payload, "write_final_receipt");
    return code;
}

int main(int argc, char **argv)
{
    int launch_fd;
    sigset_t empty_mask;
    pid_t parent_pid;

    if (argc == 2 && strcmp(argv[1], "--identity-json") == 0) {
        if (printf("{\"schema_version\":\"%s\",\"version\":\"%s\","
                   "\"platform\":\"linux\",\"pre_exec_gate\":true,"
                   "\"slurm_step_supervision\":true}\n",
                   AUTOPCG_LAUNCHER_SCHEMA,
                   AUTOPCG_LAUNCHER_VERSION) < 0) {
            return 127;
        }
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "--slurm-step-supervise") == 0) {
        return supervise_slurm_step(argc, argv);
    }
    if (argc < 5 || strcmp(argv[1], "--launch-gate-fd") != 0 ||
        strcmp(argv[3], "--") != 0 || argv[4] == NULL || argv[4][0] == '\0') {
        errno = EINVAL;
        fail("usage");
    }
    launch_fd = parse_fd(argv[2]);
    if (launch_fd < 0 || fcntl(launch_fd, F_GETFD) < 0) {
        errno = EINVAL;
        fail("launch_gate_fd");
    }

    parent_pid = getppid();
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0) {
        fail("parent_death_signal");
    }
    if (parent_pid <= 1 || getppid() != parent_pid) {
        errno = ESRCH;
        fail("parent_disappeared");
    }

    wait_for_launch(launch_fd);
    if (sigemptyset(&empty_mask) != 0 ||
        sigprocmask(SIG_SETMASK, &empty_mask, NULL) != 0) {
        fail("signal_mask");
    }
    execvp(argv[4], &argv[4]);
    fail("exec_target");
    return 127;
}
