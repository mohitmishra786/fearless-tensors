/* The tensor library for programs in C. Every function that can fail
   returns 0 or NULL then, and fl_error says why. Whatever a function
   named *_new or fl_write returns belongs to the caller, who gives it
   back with the function that is named in the comment. */
#ifndef FEARLESS_H
#define FEARLESS_H
#include <stddef.h>
#include <stdint.h>

/* The number changes when an old program would no longer work. */
#define FL_VERSION 1
uint32_t fl_version(void);

/* Why the last function of this thread failed. The text belongs to the
   library, and it is there until the next call in this thread. */
const char *fl_error(void);

/* to += a * b, where a has the shape [m, k] and b has [k, n], row by row.
   The three buffers belong to the caller and do not overlap. */
int fl_matmul(const float *a, const float *b, float *to,
              size_t m, size_t k, size_t n);

/* A language model. The bytes of both files are copied. */
typedef struct fl_model fl_model;
fl_model *fl_model_new(const uint8_t *weights, size_t weights_size,
                       const uint8_t *words, size_t words_size);
void fl_model_free(fl_model *model);

/* Go on after a prompt. Give the text back with fl_text_free. */
char *fl_write(const fl_model *model, const char *prompt, size_t tokens);
void fl_text_free(char *text);

#endif
