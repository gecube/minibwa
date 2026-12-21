// Metal host for mate rescue: see mbgpu.h and rescue.metal.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "mbgpu.h"
#include "rescue_metal.inc"   // xxd -i rescue.metal: rescue_metal, rescue_metal_len

typedef struct { int32_t gapo, gape; uint32_t n_tasks; int32_t unused; } mb_gpu_params_t; // struct Params

@interface MBGpu : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLComputePipelineState> pipeline;
@property(nonatomic, strong) id<MTLBuffer> mat;
@property(nonatomic) int32_t gapo, gape;
@end
@implementation MBGpu
@end

void *mb_gpu_init(const int8_t mat[25], int32_t gapo, int32_t gape)
{
	@autoreleasepool {
		MBGpu *g = [MBGpu new];
		NSError *err = nil;
		g.device = MTLCreateSystemDefaultDevice();
		if (g.device == nil) return 0;
		NSString *src = [[NSString alloc] initWithBytes:rescue_metal length:rescue_metal_len encoding:NSUTF8StringEncoding];
		MTLCompileOptions *opts = [MTLCompileOptions new];
		opts.preprocessorMacros = @{ @"SLEN_MAX": @(MB_GPU_QLEN_MAX / 16) };
		id<MTLLibrary> lib = [g.device newLibraryWithSource:src options:opts error:&err];
		if (lib == nil) { fprintf(stderr, "[mb_gpu] %s\n", err.localizedDescription.UTF8String); return 0; }
		g.pipeline = [g.device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rescue_sw"] error:&err];
		if (g.pipeline == nil) { fprintf(stderr, "[mb_gpu] %s\n", err.localizedDescription.UTF8String); return 0; }
		g.queue = [g.device newCommandQueue];
		int8_t m32[32] = {0};
		memcpy(m32, mat, 25);
		g.mat = [g.device newBufferWithBytes:m32 length:32 options:MTLResourceStorageModeShared];
		g.gapo = gapo, g.gape = gape;
		fprintf(stderr, "[mb_gpu] mate rescue on %s\n", g.device.name.UTF8String);
		return (__bridge_retained void*)g;
	}
}

@interface MBGpuJob : NSObject
@property(nonatomic, strong) id<MTLCommandBuffer> cmd;
@property(nonatomic, strong) id<MTLBuffer> out;
@property(nonatomic) int64_t n;
@end
@implementation MBGpuJob
@end

void *mb_gpu_submit(void *g_, int64_t n, const mb_gpu_task_t *task, const uint8_t *seq, int64_t l_seq)
{
	@autoreleasepool {
		MBGpu *g = (__bridge MBGpu*)g_;
		MBGpuJob *job = [MBGpuJob new];
		int64_t i, max_t = 0, *cnt;
		if (n == 0) return 0;
		job.n = n;
		id<MTLBuffer> tbuf = [g.device newBufferWithBytes:task length:n * sizeof(mb_gpu_task_t) options:MTLResourceStorageModeShared];
		const mb_gpu_task_t *st = (const mb_gpu_task_t*)tbuf.contents;
		for (i = 0; i < n; ++i)
			if (st[i].tlen > max_t) max_t = st[i].tlen;
		// the tasks run by target length (counting sort), so that alignments of like length share a SIMD-group
		id<MTLBuffer> obuf = [g.device newBufferWithLength:n * sizeof(uint32_t) options:MTLResourceStorageModeShared];
		uint32_t *ord = (uint32_t*)obuf.contents;
		cnt = (int64_t*)calloc(max_t + 2, sizeof(int64_t));
		for (i = 0; i < n; ++i) ++cnt[st[i].tlen + 1];
		for (i = 0; i <= max_t; ++i) cnt[i + 1] += cnt[i];
		for (i = 0; i < n; ++i) ord[cnt[st[i].tlen]++] = (uint32_t)i;
		free(cnt);
		id<MTLBuffer> sbuf = [g.device newBufferWithBytes:seq length:(l_seq > 0? l_seq : 1) options:MTLResourceStorageModeShared]; // the kernel turns its targets into row maxima
		job.out = [g.device newBufferWithLength:n * 5 * sizeof(int32_t) options:MTLResourceStorageModeShared];
		mb_gpu_params_t P = { g.gapo, g.gape, (uint32_t)n, 0 };
		job.cmd = [g.queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [job.cmd computeCommandEncoder];
		[enc setComputePipelineState:g.pipeline];
		[enc setBuffer:sbuf offset:0 atIndex:0];
		[enc setBuffer:tbuf offset:0 atIndex:1];
		[enc setBytes:&P length:sizeof(P) atIndex:2];
		[enc setBuffer:g.mat offset:0 atIndex:3];
		[enc setBuffer:job.out offset:0 atIndex:4];
		[enc setBuffer:obuf offset:0 atIndex:5];
		NSUInteger threads = (NSUInteger)((n * 16 + 31) / 32 * 32);
		NSUInteger tg = g.pipeline.maxTotalThreadsPerThreadgroup < 256? g.pipeline.maxTotalThreadsPerThreadgroup : 256;
		[enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
		[enc endEncoding];
		[job.cmd commit]; // the command buffer keeps its buffers alive until it completes
		return (__bridge_retained void*)job;
	}
}

int mb_gpu_wait(void *job_, int32_t *out, double *gpu_sec)
{
	@autoreleasepool {
		MBGpuJob *job = (__bridge_transfer MBGpuJob*)job_;
		if (job == nil) return 0;
		[job.cmd waitUntilCompleted];
		if (job.cmd.error != nil) { fprintf(stderr, "[mb_gpu] %s\n", job.cmd.error.localizedDescription.UTF8String); return -1; }
		if (gpu_sec) *gpu_sec += job.cmd.GPUEndTime - job.cmd.GPUStartTime;
		memcpy(out, job.out.contents, job.n * 5 * sizeof(int32_t)); // the kernel wrote them in the tasks' order
		return 0;
	}
}

/*****************************************
 * Extension DP: extd2.metal, see mbgpu.h *
 *****************************************/

#include "extd2_metal.inc"   // xxd -i extd2.metal: extd2_metal, extd2_metal_len

#define D2_SEG 16            // lanes per call: two calls per SIMD-group
#define D2_NT (32 / D2_SEG)
#define D2_ROWS_MAX (MB_D2_QLEN_MAX + MB_D2_TLEN_MAX - 1)
#define D2_SLOT ((D2_ROWS_MAX * 208 + 4 * D2_ROWS_MAX + 127) / 128 * 128) // direction bytes and row offsets of one call

typedef struct { // struct Params in extd2.metal
	int32_t q, e, q2, e2, sc_mch, sc_mis, sc_N, max_sc, m, long_thres, long_diff;
	uint32_t n_tasks, slot_bytes, pad;
} mb_d2_params_t;


// A batch's job goes to the GPU in chunks of its sorted calls, the biggest first, each a command buffer of about
// MB_GPU_EXTD2_CHUNK_MS (200) ms, at most two on the GPU at a time and the oldest job's first. When the mapping
// threads come to wait for a job, it is closed: they wait only for its chunks already on the GPU, and the calls
// of the chunks not sent are computed on the CPU in the replay (MB_D2_LEFT). A slow GPU so gets less of the work
// instead of holding the threads, and no command buffer runs long enough to meet the GPU's timeout.
#define D2_FIRST_CHUNK 32768 // calls in the first chunk, before the GPU's speed is known
#define D2_FAIL_MAX    3     // after this many failed chunks the GPU is left alone

@interface MBGpuD2 : NSObject {
@public
	pthread_mutex_t mx; // guards the chunk state of the jobs and of the GPU
	pthread_cond_t cv;  // a chunk finished
}
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLComputePipelineState> pipeline;
@property(nonatomic, strong) id<MTLBuffer> scratch; // tracked: Metal runs the chunks that write it one after the other
@property(nonatomic) mb_d2_params_t params;
@property(nonatomic) int64_t groups; // threadgroups per chunk at most, each with D2_NT calls at a time
@property(nonatomic, strong) NSMutableArray *open; // jobs not closed yet, oldest first
@property(nonatomic) int inflight, max_inflight; // chunks on the GPU, of all jobs
@property(nonatomic) double chunk_sec; // a chunk's aim on the GPU; 0: a job is one chunk
@property(nonatomic) double sec_per_cost; // learnt from the chunks done
@property(nonatomic) double last_end; // when the GPU finished the last chunk
@property(nonatomic) int failed;
@end
@implementation MBGpuD2
@end

@interface MBGpuD2Job : NSObject
@property(nonatomic, strong) MBGpuD2 *g;
@property(nonatomic, strong) id<MTLBuffer> tbuf, sbuf, obuf, out;
@property(nonatomic) int64_t n, next; // calls; the first one (in ord) not sent
@property(nonatomic) int inflight, closed;
@property(nonatomic) double gpu_sec, cost, cost_done; // the job's work (d2_cost), and the GPU's part of it
@property(nonatomic, strong) NSMutableData *bad; // int64_t pairs: ord ranges of chunks that failed
@end
@implementation MBGpuD2Job
@end

void *mb_gpu_d2_init(const int8_t mat[25], int32_t q, int32_t e, int32_t q2, int32_t e2)
{
	@autoreleasepool {
		MBGpuD2 *g = [MBGpuD2 new];
		NSError *err = nil;
		mb_d2_params_t P;
		int32_t t, max_sc = mat[0], min_sc = mat[1];
		const char *s;
		g.device = MTLCreateSystemDefaultDevice();
		if (g.device == nil) return 0;
		if (q2 + e2 < q + e) t = q, q = q2, q2 = t, t = e, e = e2, e2 = t; // as ksw_extd2_sse() orders them
		for (t = 1; t < 25; ++t) max_sc = max_sc > mat[t]? max_sc : mat[t], min_sc = min_sc < mat[t]? min_sc : mat[t];
		if (-min_sc > 2 * (q + e)) return 0; // ksw_extd2_sse() returns at once: leave it to the CPU
		memset(&P, 0, sizeof(P));
		P.q = q, P.e = e, P.q2 = q2, P.e2 = e2;
		P.sc_mch = mat[0], P.sc_mis = mat[1], P.sc_N = mat[24] == 0? -e2 : mat[24], P.max_sc = max_sc, P.m = 5;
		P.long_thres = e != e2? (q2 - q) / (e - e2) - 1 : 0;
		if (q2 + e2 + P.long_thres * e2 > q + e + P.long_thres * e) ++P.long_thres;
		P.long_diff = P.long_thres * (e - e2) - (q2 - q) - e2;
		P.slot_bytes = D2_SLOT;
		g.params = P;
		g.groups = (s = getenv("MB_GPU_EXTD2_TG")) != 0? atol(s) : 640;
		if (g.groups < 1) g.groups = 1;
		g.chunk_sec = ((s = getenv("MB_GPU_EXTD2_CHUNK_MS")) != 0? atof(s) : 200.0) * 1e-3;
		g.max_inflight = (s = getenv("MB_GPU_EXTD2_INFLIGHT")) != 0? atoi(s) : 2;
		if (g.max_inflight < 1) g.max_inflight = 1;
		g.open = [NSMutableArray new];
		pthread_mutex_init(&g->mx, 0);
		pthread_cond_init(&g->cv, 0);
		NSString *src = [[NSString alloc] initWithBytes:extd2_metal length:extd2_metal_len encoding:NSUTF8StringEncoding];
		MTLCompileOptions *opts = [MTLCompileOptions new];
		opts.preprocessorMacros = @{ @"SEG": @(D2_SEG), @"NSG": @1, @"T16_MAX": @(MB_D2_TLEN_MAX) };
		id<MTLLibrary> lib = [g.device newLibraryWithSource:src options:opts error:&err];
		if (lib == nil) { fprintf(stderr, "[mb_gpu] %s\n", err.localizedDescription.UTF8String); return 0; }
		g.pipeline = [g.device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"extd2"] error:&err];
		if (g.pipeline == nil) { fprintf(stderr, "[mb_gpu] %s\n", err.localizedDescription.UTF8String); return 0; }
		g.queue = [g.device newCommandQueue];
		g.scratch = [g.device newBufferWithLength:(NSUInteger)g.groups * D2_NT * D2_SLOT options:MTLResourceStorageModePrivate];
		if (g.scratch == nil) return 0;
		fprintf(stderr, "[mb_gpu] extension DP on %s, %lld threadgroups, chunks of %.0f ms, %d at a time\n",
				g.device.name.UTF8String, (long long)g.groups, g.chunk_sec * 1e3, g.max_inflight);
		return (__bridge_retained void*)g;
	}
}

static const mb_gpu_d2task_t *d2_sort_tasks; // qsort has no context argument; set under d2_sort_lock
static int d2_cmp(const void *a, const void *b)
{ // by flag, then target and query length, all descending: calls of a SIMD-group take the same branches
	const mb_gpu_d2task_t *x = &d2_sort_tasks[*(const uint32_t*)a], *y = &d2_sort_tasks[*(const uint32_t*)b];
	if (x->flag != y->flag) return x->flag > y->flag? -1 : 1;
	if (x->tlen != y->tlen) return x->tlen > y->tlen? -1 : 1;
	if (x->qlen != y->qlen) return x->qlen > y->qlen? -1 : 1;
	return 0;
}

static inline double d2_cost(const mb_gpu_d2task_t *t)
{ // the kernel's work on a call: anti-diagonals times 16-column blocks of the band (ncol16 in extd2.metal)
	int32_t w = t->w < 0? (t->qlen > t->tlen? t->qlen : t->tlen) : t->w, b = t->qlen < t->tlen? t->qlen : t->tlen;
	if (b > w + 1) b = w + 1;
	return (double)(t->qlen + t->tlen) * ((b + 15) / 16 + 1);
}

static void d2_pump(MBGpuD2 *g);

static void d2_send(MBGpuD2 *g, MBGpuD2Job *job) // with g->mx held
{
	const mb_gpu_d2task_t *task = (const mb_gpu_d2task_t*)job.tbuf.contents;
	const uint32_t *ord = (const uint32_t*)job.obuf.contents;
	int64_t st = job.next, en = st, groups, min_n = g.groups * D2_NT * 4;
	double cost = 0, budget = g.chunk_sec <= 0? 1e300 : g.sec_per_cost > 0? g.chunk_sec / g.sec_per_cost : 0;
	if (budget > 0) {
		while (en < job.n && (cost < budget || en - st < min_n)) cost += d2_cost(&task[ord[en++]]);
	} else {
		while (en < job.n && en - st < D2_FIRST_CHUNK) cost += d2_cost(&task[ord[en++]]);
	}
	id<MTLBuffer> counter = [g.device newBufferWithLength:4 options:MTLResourceStorageModeShared];
	*(uint32_t*)counter.contents = (uint32_t)st;
	groups = (en - st + D2_NT - 1) / D2_NT;
	if (groups > g.groups) groups = g.groups;
	mb_d2_params_t P = g.params;
	P.n_tasks = (uint32_t)en, P.pad = 0;
	id<MTLCommandBuffer> cmd = [g.queue commandBuffer];
	id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
	[enc setComputePipelineState:g.pipeline];
	[enc setBuffer:job.sbuf offset:0 atIndex:0];
	[enc setBuffer:job.tbuf offset:0 atIndex:1];
	[enc setBytes:&P length:sizeof(P) atIndex:2];
	[enc setBuffer:job.out offset:0 atIndex:3];
	[enc setBuffer:g.scratch offset:0 atIndex:4];
	[enc setBuffer:counter offset:0 atIndex:5];
	[enc setBuffer:job.obuf offset:0 atIndex:6];
	[enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
	[enc endEncoding];
	job.next = en, job.inflight += 1, g.inflight += 1;
	[cmd addCompletedHandler:^(id<MTLCommandBuffer> c) {
		double sec;
		pthread_mutex_lock(&g->mx);
		// a chunk queued behind another one starts, for Metal, before that one ends
		sec = c.GPUEndTime - (c.GPUStartTime > g.last_end? c.GPUStartTime : g.last_end);
		if (g.last_end < c.GPUEndTime) g.last_end = c.GPUEndTime;
		if (c.error != nil) {
			int64_t r[2] = { st, en };
			[job.bad appendBytes:r length:sizeof(r)];
			job.closed = 1; // the rest of this job goes to the CPU
			if (++g.failed <= D2_FAIL_MAX)
				fprintf(stderr, "[mb_gpu] a chunk of %lld calls failed, the CPU computes them%s: %s\n", (long long)(en - st),
						g.failed == D2_FAIL_MAX? "; the GPU is not used for the extension any more" : "",
						c.error.localizedDescription.UTF8String);
		} else {
			job.gpu_sec += sec, job.cost_done += cost;
			if (sec > 0 && cost > 0) g.sec_per_cost = g.sec_per_cost > 0? 0.7 * g.sec_per_cost + 0.3 * sec / cost : sec / cost;
		}
		job.inflight -= 1, g.inflight -= 1;
		@autoreleasepool { d2_pump(g); }
		pthread_cond_broadcast(&g->cv);
		pthread_mutex_unlock(&g->mx);
	}];
	[cmd commit];
}

static void d2_pump(MBGpuD2 *g) // with g->mx held: the oldest jobs' calls first
{
	for (MBGpuD2Job *j in g.open)
		while (g.inflight < g.max_inflight && !j.closed && j.next < j.n && g.failed < D2_FAIL_MAX)
			d2_send(g, j);
}

int mb_gpu_d2_usable(void *g_)
{
	MBGpuD2 *g = (__bridge MBGpuD2*)g_;
	int ok;
	pthread_mutex_lock(&g->mx);
	ok = g.failed < D2_FAIL_MAX;
	pthread_mutex_unlock(&g->mx);
	return ok;
}

void *mb_gpu_d2_submit(void *g_, int64_t n, const mb_gpu_d2task_t *task, const uint8_t *seq, int64_t l_seq)
{
	@autoreleasepool {
		MBGpuD2 *g = (__bridge MBGpuD2*)g_;
		MBGpuD2Job *job;
		int64_t i;
		if (n == 0 || g.failed >= D2_FAIL_MAX) return 0;
		job = [MBGpuD2Job new];
		job.g = g, job.n = n, job.bad = [NSMutableData new];
		job.tbuf = [g.device newBufferWithBytes:task length:n * sizeof(mb_gpu_d2task_t) options:MTLResourceStorageModeShared];
		job.sbuf = [g.device newBufferWithBytes:seq length:(l_seq > 0? l_seq : 1) options:MTLResourceStorageModeShared];
		job.obuf = [g.device newBufferWithLength:n * sizeof(uint32_t) options:MTLResourceStorageModeShared];
		uint32_t *ord = (uint32_t*)job.obuf.contents;
		for (i = 0; i < n; ++i) ord[i] = (uint32_t)i, job.cost += d2_cost(&task[i]);
		@synchronized (g) {
			d2_sort_tasks = (const mb_gpu_d2task_t*)job.tbuf.contents;
			qsort(ord, n, sizeof(uint32_t), d2_cmp);
		}
		job.out = [g.device newBufferWithLength:n * MB_D2_OUT_N * sizeof(int32_t) options:MTLResourceStorageModeShared];
		pthread_mutex_lock(&g->mx);
		[g.open addObject:job];
		d2_pump(g);
		pthread_mutex_unlock(&g->mx);
		return (__bridge_retained void*)job;
	}
}

static void d2_close(MBGpuD2Job *job) // waits for its chunks on the GPU; it sends no more
{
	MBGpuD2 *g = job.g;
	pthread_mutex_lock(&g->mx);
	job.closed = 1;
	while (job.inflight > 0) pthread_cond_wait(&g->cv, &g->mx);
	[g.open removeObject:job];
	@autoreleasepool { d2_pump(g); } // the next job's turn
	pthread_mutex_unlock(&g->mx);
}

const int32_t *mb_gpu_d2_wait(void *job_, double *gpu_sec, double *share)
{
	@autoreleasepool {
		MBGpuD2Job *job = (__bridge MBGpuD2Job*)job_;
		int32_t *out;
		const uint32_t *ord;
		const int64_t *bad;
		int64_t i, k, n_bad;
		if (job == nil) return 0;
		d2_close(job);
		out = (int32_t*)job.out.contents, ord = (const uint32_t*)job.obuf.contents;
		for (i = job.next; i < job.n; ++i) // not sent: the CPU computes them
			out[(int64_t)ord[i] * MB_D2_OUT_N + 10] = MB_D2_LEFT;
		bad = (const int64_t*)job.bad.bytes, n_bad = (int64_t)(job.bad.length / (2 * sizeof(int64_t)));
		for (k = 0; k < n_bad; ++k)
			for (i = bad[2 * k]; i < bad[2 * k + 1]; ++i)
				out[(int64_t)ord[i] * MB_D2_OUT_N + 10] = MB_D2_LEFT;
		if (gpu_sec) *gpu_sec += job.gpu_sec;
		if (share) *share = job.cost > 0? job.cost_done / job.cost : 1.0;
		return out;
	}
}

void mb_gpu_d2_release(void *job_)
{
	@autoreleasepool {
		MBGpuD2Job *job = (__bridge_transfer MBGpuD2Job*)job_;
		if (job != nil) d2_close(job);
	}
}
