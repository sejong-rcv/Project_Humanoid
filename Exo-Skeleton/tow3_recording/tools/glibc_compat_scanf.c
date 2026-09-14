#include <features.h>

#if defined(__GLIBC__) && !__GLIBC_PREREQ(2, 38)

#include <stdarg.h>
#include <stdio.h>

int __isoc23_sscanf(const char *restrict input,
                    const char *restrict format, ...)
{
    va_list args;
    va_start(args, format);
    const int result = vsscanf(input, format, args);
    va_end(args);
    return result;
}

int __isoc23_fscanf(FILE *restrict stream,
                    const char *restrict format, ...)
{
    va_list args;
    va_start(args, format);
    const int result = vfscanf(stream, format, args);
    va_end(args);
    return result;
}

#endif
