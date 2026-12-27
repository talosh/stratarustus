// N threads that only compute, for S seconds: hog N S
#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>
static void* spin(void* p) { (void) p; volatile double x = 1; for (;;) x = x * 1.0000001 + 1e-9; return 0; }
int main(int c, char** v) { (void) c; pthread_t t; alarm(atoi(v[2])); for (int i = 0; i < atoi(v[1]); ++i) pthread_create(&t, 0, spin, 0); pause(); }
