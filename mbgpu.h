#ifndef MBGPU_H
#define MBGPU_H

/* Mate rescue on the GPU (Metal), MB_GPU=1.
 *
 * Pairing runs twice per batch. The collect pass runs mb_pair() up to mate rescue and records each local
 * SW the rescue would do (the window, after the ungapped prefilter), without aligning. The GPU then aligns
 * them all, giving ksw_ll_u8_core()'s answers byte for byte. The replay pass runs mb_pair() as usual, and
 * mb_matesw_align() takes the GPU's answer for a call instead of computing it. A call is known by
 * (candidate, direction), so the candidates replay skips after a rescue are just not read. */

#include <stdint.h>
#include "ksw2.h"

#define MB_GPU_QLEN_MAX 160   /* 16 * SLEN_MAX in rescue.metal; longer reads align on the CPU */

#define MB_R_COLLECT 1
#define MB_R_REPLAY  2

typedef struct {
	int32_t frag, key;          /* fragment; call within it: candidate * 4 + direction */
	int32_t qlen, tlen, minsc;
	int64_t seq_off;            /* query then target, in mb_rctx_t::seq */
} mb_rjob_t;

typedef struct {
	int32_t mode, frag, cur_i, cur_dir;
	/* collect */
	int64_t n_job, m_job, l_seq, m_seq;
	mb_rjob_t *job;
	uint8_t *seq;
	/* replay */
	const int32_t *rkey, *rres; /* rres: score, te, qe, score2, te2 per call */
	int32_t rn, rpos;
	int64_t n_gpu, n_cpu;
} mb_rctx_t;

extern _Thread_local mb_rctx_t *mb_rctx;

/* the scoring mb_matesw_align() uses, so the GPU uses the same */
struct mb_opt_s;
void mb_matesw_scoring(const void *opt, int8_t mat[25], int32_t *gapo, int32_t *gape);

/* gpu.m; must match struct Task in rescue.metal */
typedef struct {
	uint32_t q_off, t_off;
	uint16_t qlen, tlen, minsc, pad;
} mb_gpu_task_t;

#ifdef MB_HAVE_GPU
void *mb_gpu_init(const int8_t mat[25], int32_t gapo, int32_t gape);
/* starts aligning n tasks (inputs are copied) and returns at once; 0 if n == 0 */
void *mb_gpu_submit(void *g, int64_t n, const mb_gpu_task_t *task, const uint8_t *seq, int64_t l_seq);
/* waits for a submitted job, writing 5 int32 per task to out in the tasks' order; 0 on success */
int mb_gpu_wait(void *job, int32_t *out, double *gpu_sec);
#else
static inline void *mb_gpu_init(const int8_t mat[25], int32_t gapo, int32_t gape) { (void)mat; (void)gapo; (void)gape; return 0; }
static inline void *mb_gpu_submit(void *g, int64_t n, const mb_gpu_task_t *task, const uint8_t *seq, int64_t l_seq)
{ (void)g; (void)n; (void)task; (void)seq; (void)l_seq; return 0; }
static inline int mb_gpu_wait(void *job, int32_t *out, double *gpu_sec) { (void)job; (void)out; (void)gpu_sec; return -1; }
#endif

#endif
