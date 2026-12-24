/* Call AFsp PQevalAudio's unchanged main(), renamed pq_main, in one process.
   Arguments: a log for its printout, then reference and test paths, pair after pair.
   Each input line lists pair indices to score. WAV reading and table setup stay
   inside each call. AFsp leaks memory per call, so keep the number of calls small. */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int pq_main(int argc, const char *argv[]);

int main(int argc, const char *argv[])
{
    char line[256];
    FILE *reply;

    if (argc < 4 || !(reply = fdopen(dup(1), "w")) || !freopen(argv[1], "w", stdout))
        return 2;
    while (fgets(line, sizeof line, stdin)) {
        char *next = line, *end;
        for (long i = strtol(next, &end, 10); end != next; i = strtol(next = end, &end, 10)) {
            const char *args[] = {"PQevalAudio", "-i", "0",
                                  argv[2 + 2 * i], argv[3 + 2 * i], NULL};
            pq_main(5, args);
        }
        fflush(stdout);
        fprintf(reply, "ok\n");
        fflush(reply);
    }
    return 0;
}
