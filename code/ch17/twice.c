/* A mistake that no compiler sees. Usage: twice WEIGHTS VOCABULARY */
#include "fearless.h"
#include <stdio.h>
#include <stdlib.h>

static uint8_t *read_all(const char *path, size_t *size) {
    FILE *file = fopen(path, "rb");
    if (!file) exit(2);
    fseek(file, 0, SEEK_END);
    *size = (size_t)ftell(file);
    rewind(file);
    uint8_t *all = malloc(*size);
    if (!all || fread(all, 1, *size, file) != *size) exit(2);
    fclose(file);
    return all;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    size_t n, m;
    uint8_t *weights = read_all(argv[1], &n), *words = read_all(argv[2], &m);
    fl_model *model = fl_model_new(weights, n, words, m);
    free(weights);
    free(words);
    if (!model) return 2;
    /* ANCHOR: twice */
    char *text = fl_write(model, "The end", 5);
    fl_model_free(model);
    puts(text);                       /* right: it has its own memory */
    char *more = fl_write(model, text, 5); /* wrong: no model is left */
    /* ANCHOR_END: twice */
    fl_text_free(text);
    fl_text_free(more);
    return 0;
}
