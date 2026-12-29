// Muse Glimmer 1.5 vision oracle: llama.cpp (79513e8) CPU, mtmd + libllama.
// usage: oracle <llm.gguf> <mmproj.gguf> <image.ppm> <prompt.txt> <outdir> <n_gen> <threads> <max_image_tokens>
//   n_gen == 0: the llm is opened vocab-only (tokenisation only), nothing is decoded.
// Writes into outdir:
//   meta.txt          chunk layout (text token ids, image chunk geometry), generated ids and text
//   embd.f32          projected image embeddings (n_tok x n_embd, pre-norm, what mtmd_get_output_embd returns)
//   logits0.f32       logits of the last prompt position (n_gen > 0)
//   trace/<name>.f32  named vision-graph tensors (full contents) + trace/index.txt "name ne0 ne1 ne2 ne3"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

static char g_outdir[1024];
static FILE * g_index = NULL;
static int g_inp_raw_done = 0;

static unsigned char * read_ppm(const char * path, int * w, int * h) {
    FILE * f = fopen(path, "rb"); if (!f) return NULL;
    char magic[3] = {0}; int maxv;
    if (fscanf(f, "%2s %d %d %d", magic, w, h, &maxv) != 4 || strcmp(magic, "P6")) { fclose(f); return NULL; }
    fgetc(f);
    size_t n = (size_t)(*w) * (*h) * 3;
    unsigned char * d = malloc(n);
    if (fread(d, 1, n, f) != n) { fclose(f); return NULL; }
    fclose(f);
    return d;
}

static int wanted(const char * n) {
    static const char * exact[] = { "after_posemb", "after_sp_perm", "pre_ln", "after_inv_perm", "encoder_out", "projected", NULL };
    for (int i = 0; exact[i]; i++) if (!strcmp(n, exact[i])) return 1;
    if (!strncmp(n, "layer_out-", 10)) return 1;
    if (!strncmp(n, "attn_out-", 9)) return 1;
    if (!strncmp(n, "ffn_out-", 8)) return 1;
    if (!strncmp(n, "Qcur_pos-", 9) || !strncmp(n, "Kcur_pos-", 9)) {
        int il = atoi(strrchr(n, '-') + 1); return il == 0 || il == 3 || il == 49;
    }
    return 0;
}

static void dump(const char * name, const struct ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32) { fprintf(stderr, "skip %s type %d\n", name, (int) t->type); return; }
    size_t n = (size_t) t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3] * sizeof(float);
    float * buf = malloc(n);
    float * w = buf;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) for (int64_t i2 = 0; i2 < t->ne[2]; i2++) for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
        ggml_backend_tensor_get(t, w, i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1], t->ne[0] * sizeof(float));
        w += t->ne[0];
    }
    char path[1280];
    snprintf(path, sizeof path, "%s/trace/%s.f32", g_outdir, name);
    FILE * f = fopen(path, "wb"); fwrite(buf, 1, n, f); fclose(f);
    fprintf(g_index, "%s %lld %lld %lld %lld\n", name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
    free(buf);
}

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    (void) ud;
    if (ask) {
        if (t->op == GGML_OP_IM2COL && !g_inp_raw_done) return true;
        return wanted(t->name);
    }
    if (t->op == GGML_OP_IM2COL && !g_inp_raw_done) {
        g_inp_raw_done = 1;
        dump("inp_raw", t->src[1]);
        return true;
    }
    if (wanted(t->name)) dump(t->name, t);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 9) { fprintf(stderr, "usage\n"); return 2; }
    const char * llm = argv[1], * mmproj = argv[2], * img = argv[3], * promptf = argv[4], * outdir = argv[5];
    int n_gen = atoi(argv[6]), threads = atoi(argv[7]), max_tok = atoi(argv[8]);
    snprintf(g_outdir, sizeof g_outdir, "%s", outdir);
    char path[1280];
    snprintf(path, sizeof path, "%s/trace", outdir);
    #ifdef _WIN32
    char cmd[1400]; snprintf(cmd, sizeof cmd, "mkdir \"%s\" 2>nul", path); system(cmd);
    #else
    char cmd[1400]; snprintf(cmd, sizeof cmd, "mkdir -p \"%s\"", path); system(cmd);
    #endif
    snprintf(path, sizeof path, "%s/trace/index.txt", outdir);
    g_index = fopen(path, "w");

    ggml_backend_load_all();
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = (n_gen == 0);
    struct llama_model * model = llama_model_load_from_file(llm, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    struct llama_context * lctx = NULL;
    if (n_gen > 0) {
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 12288; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_threads = threads; cp.n_threads_batch = threads;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        lctx = llama_init_from_model(model, cp);
        if (!lctx) { fprintf(stderr, "ctx failed\n"); return 1; }
    }

    struct mtmd_context_params mcp = mtmd_context_params_default();
    mcp.use_gpu = false; mcp.n_threads = threads; mcp.print_timings = false;
    mcp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; mcp.warmup = false;
    if (max_tok > 0) mcp.image_max_tokens = max_tok;
    if (!getenv("GLIMMER_NO_TRACE")) { mcp.cb_eval = cb_eval; mcp.cb_eval_user_data = NULL; }
    mtmd_context * mctx = mtmd_init_from_file(mmproj, model, mcp);
    if (!mctx) { fprintf(stderr, "mtmd init failed\n"); return 1; }

    FILE * pf = fopen(promptf, "rb"); fseek(pf, 0, SEEK_END); long pl = ftell(pf); fseek(pf, 0, SEEK_SET);
    char * prompt = calloc(pl + 1, 1); fread(prompt, 1, pl, pf); fclose(pf);

    snprintf(path, sizeof path, "%s/meta.txt", outdir);
    FILE * meta = fopen(path, "w");

    int w = 0, h = 0;
    unsigned char * px = read_ppm(img, &w, &h);
    if (!px) { fprintf(stderr, "ppm read failed\n"); return 1; }
    mtmd_bitmap * bmp = mtmd_bitmap_init(w, h, px);
    const mtmd_bitmap * bitmaps[1] = { bmp };
    struct mtmd_input_text txt = { prompt, strlen(prompt), false, true };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    int32_t rc = mtmd_tokenize(mctx, chunks, &txt, bitmaps, 1);
    if (rc) { fprintf(stderr, "tokenize rc=%d\n", rc); return 1; }
    size_t nc = mtmd_input_chunks_size(chunks);
    for (size_t i = 0; i < nc; i++) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n; const llama_token * tk = mtmd_input_chunk_get_tokens_text(c, &n);
            fprintf(meta, "text %zu", n);
            for (size_t j = 0; j < n; j++) fprintf(meta, " %d", tk[j]);
            fprintf(meta, "\n");
        } else {
            size_t n = mtmd_input_chunk_get_n_tokens(c);
            fprintf(meta, "image %zu n_pos %d w %d h %d\n", n, (int) mtmd_input_chunk_get_n_pos(c), w, h);
            if (mtmd_encode_chunk(mctx, c)) { fprintf(stderr, "encode failed\n"); return 1; }
            float * e = mtmd_get_output_embd(mctx);
            int ne = llama_model_n_embd_inp(model); if (ne == 0) ne = 6656;
            snprintf(path, sizeof path, "%s/embd.f32", outdir);
            FILE * ef = fopen(path, "wb"); fwrite(e, sizeof(float), n * ne, ef); fclose(ef);
            fprintf(meta, "embd_dim %d\n", ne);
        }
    }
    fclose(g_index);
    if (n_gen > 0) {
        llama_pos n_past = 0;
        rc = mtmd_helper_eval_chunks(mctx, lctx, chunks, 0, 0, 512, true, &n_past);
        if (rc) { fprintf(stderr, "eval rc=%d\n", rc); return 1; }
        const struct llama_vocab * vocab = llama_model_get_vocab(model);
        int nv = llama_vocab_n_tokens(vocab);
        fprintf(meta, "n_vocab %d n_past %d\n", nv, (int) n_past);
        float * lg = llama_get_logits_ith(lctx, -1);
        snprintf(path, sizeof path, "%s/logits0.f32", outdir);
        FILE * lf = fopen(path, "wb"); fwrite(lg, sizeof(float), nv, lf); fclose(lf);
        fprintf(meta, "gen");
        char text[1 << 16]; text[0] = 0; size_t tl = 0;
        for (int g = 0; g < n_gen; g++) {
            int best = 0;
            for (int i = 1; i < nv; i++) if (lg[i] > lg[best]) best = i;
            fprintf(meta, " %d", best);
            if (llama_vocab_is_eog(vocab, best)) break;
            char piece[256]; int pn = llama_token_to_piece(vocab, best, piece, sizeof piece, 0, true);
            if (pn > 0 && tl + pn < sizeof text - 1) { memcpy(text + tl, piece, pn); tl += pn; text[tl] = 0; }
            llama_token tok = best;
            struct llama_batch b = llama_batch_get_one(&tok, 1);
            if (llama_decode(lctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
            lg = llama_get_logits_ith(lctx, -1);
        }
        fprintf(meta, "\ntext_bytes_hex ");
        for (size_t i = 0; i < tl; i++) fprintf(meta, "%02x", (unsigned char) text[i]);
        fprintf(meta, "\n");
    }
    fclose(meta);
    return 0;
}
