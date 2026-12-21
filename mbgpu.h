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

/* Extension DP on the GPU, MB_GPU_EXTD2=1.
 *
 * In the mapping step, the collect pass maps every read of the batch up to the base alignment and runs the
 * alignment once on copies, recording each ksw_extd2_sse() call (inputs and sequences) instead of computing it;
 * a call stands in as "no Z-drop, no CIGAR", which leaves the inputs of the later calls of the hit as they will
 * be (except after a Z-drop in gap filling). The batch's calls go to the GPU as one job (extd2.metal:
 * ksw_extd2_sse's answers byte for byte, CIGAR included), sorted, the biggest first, and sent in chunks of about
 * 200 ms (MB_GPU_EXTD2_CHUNK_MS; 0 sends the job whole; a command buffer costs the GPU ~8 ms more), two at a time, the oldest job's first. In the output
 * step, while the next batch maps, the threads wait for the job's chunks already on the GPU, and the chunks not
 * sent are left to the CPU (MB_D2_LEFT): a slow GPU takes less of the work instead of holding the threads, and
 * no command buffer runs long. The replay pass then aligns the reads as usual, and a ksw_extd2_sse() call takes
 * the GPU's answer when its inputs and sequences are those of the recorded call, byte for byte; any other call
 * is computed on the CPU. Pairing follows; with mate rescue on the GPU too (MB_GPU=1), the next batch's job is
 * sent only after this pairing, so that the rescue job does not wait behind it. The reads wait between the steps in malloc'ed memory, so this needs the
 * build without kalloc (the default, with mimalloc). */

#define MB_D2_QLEN_MAX  192
#define MB_D2_TLEN_MAX  256
#define MB_D2_CIGAR_MAX 32
#define MB_D2_OUT_N     (11 + MB_D2_CIGAR_MAX) /* max, zdropped, max_q, max_t, mqe, mqe_t, mte, mte_q, score, reach_end, n_cigar, cigar[] */
#define MB_D2_LEFT      (-2)  /* n_cigar of a call the GPU did not compute: the CPU does (-1: the CIGAR did not fit) */

#define MB_D2_COLLECT 1
#define MB_D2_REPLAY  2

typedef struct { /* struct Task in extd2.metal */
	uint32_t q_off, t_off;
	uint16_t qlen, tlen;
	int16_t w, zdrop, end_bonus;
	uint16_t flag;
} mb_gpu_d2task_t;

typedef struct {
	int32_t mode;
	int8_t mat[25], q, e, q2, e2; /* the scoring the GPU was set up with */
	/* collect */
	int64_t n_task, m_task, l_seq, m_seq;
	mb_gpu_d2task_t *task;
	uint8_t *seq;
	/* replay: the calls of the read being aligned */
	const mb_gpu_d2task_t *rtask;
	const uint8_t *rseq;
	const int32_t *rout;
	int64_t rpos, rend;
	int64_t n_gpu, n_cpu, n_miss, n_left;
	/* collect: adapted options, one copy per run of reads of one length (map-main.c) */
	void **opt;
	int32_t n_opt, m_opt, opt_len;
} mb_d2ctx_t;

extern _Thread_local mb_d2ctx_t *mb_d2ctx;

/* align.c: takes or records a ksw_extd2_sse() call; 0 when the CPU is to compute it */
int mb_d2_hook(int qlen, const uint8_t *qseq, int tlen, const uint8_t *tseq, const int8_t *mat, int8_t q, int8_t e,
			   int8_t q2, int8_t e2, int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez);

#ifdef MB_HAVE_GPU
void *mb_gpu_d2_init(const int8_t mat[25], int32_t q, int32_t e, int32_t q2, int32_t e2);
/* starts n tasks (inputs are copied); 0 if n == 0 */
void *mb_gpu_d2_submit(void *g, int64_t n, const mb_gpu_d2task_t *task, const uint8_t *seq, int64_t l_seq);
/* 0 once chunks kept failing: the extension is then left to the CPU */
int mb_gpu_d2_usable(void *g);
/* closes the job and waits for its chunks on the GPU; the answers (MB_D2_OUT_N int32 per task, in the tasks'
 * order, MB_D2_LEFT for the calls not sent) stay valid until mb_gpu_d2_release(); *share: the GPU's part of the
 * job's work */
const int32_t *mb_gpu_d2_wait(void *job, double *gpu_sec, double *share);
void mb_gpu_d2_release(void *job);
#else
static inline void *mb_gpu_d2_init(const int8_t mat[25], int32_t q, int32_t e, int32_t q2, int32_t e2) { (void)mat; (void)q; (void)e; (void)q2; (void)e2; return 0; }
static inline void *mb_gpu_d2_submit(void *g, int64_t n, const mb_gpu_d2task_t *task, const uint8_t *seq, int64_t l_seq)
{ (void)g; (void)n; (void)task; (void)seq; (void)l_seq; return 0; }
static inline const int32_t *mb_gpu_d2_wait(void *job, double *gpu_sec, double *share) { (void)job; (void)gpu_sec; (void)share; return 0; }
static inline void mb_gpu_d2_release(void *job) { (void)job; }
static inline int mb_gpu_d2_usable(void *g) { (void)g; return 0; }
#endif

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
