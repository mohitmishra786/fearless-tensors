/* What the reference program writes, as numbers: for each prompt a line
   with its tokens and a line with the first 100 tokens after it. The
   next token is always the one with the largest score.
   Usage: reference MODEL VOCABULARY PROMPT... */
#define TESTING /* leaves out the main function of run.c */
#include "run.c"

int main(int argc, char **argv) {
    enum { NEW = 100 };
    Transformer model;
    Tokenizer words;
    build_transformer(&model, argv[1]);
    build_tokenizer(&words, argv[2], model.config.vocab_size);
    for (int p = 3; p < argc; p++) {
        int *tokens = malloc((strlen(argv[p]) + 3) * sizeof(int));
        int count = 0;
        encode(&words, argv[p], 1, 0, tokens, &count);
        for (int i = 0; i < count; i++)
            printf("%d%c", tokens[i], i + 1 < count ? ' ' : '\n');
        int token = tokens[0];
        for (int at = 0; at < count + NEW - 1; at++) {
            float *scores = forward(&model, token, at);
            if (at + 1 < count) {
                token = tokens[at + 1];
                continue;
            }
            token = sample_argmax(scores, model.config.vocab_size);
            printf("%d%c", token, at < count + NEW - 2 ? ' ' : '\n');
        }
        free(tokens);
    }
    return 0;
}
