// Metal host for mate rescue: see mbgpu.h and rescue.metal.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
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

@interface MBGpuD2 : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLComputePipelineState> pipeline;
@property(nonatomic, strong) id<MTLBuffer> scratch; // the jobs run one after the other on the queue: one is enough
@property(nonatomic) mb_d2_params_t params;
@property(nonatomic) int64_t groups; // threadgroups per job, each with D2_NT calls at a time
@end
@implementation MBGpuD2
@end

@interface MBGpuD2Job : NSObject
@property(nonatomic, strong) id<MTLCommandBuffer> cmd;
@property(nonatomic, strong) id<MTLBuffer> out;
@property(nonatomic, strong) MBGpuD2 *g;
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
		fprintf(stderr, "[mb_gpu] extension DP on %s, %lld threadgroups a job\n", g.device.name.UTF8String, (long long)g.groups);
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

void *mb_gpu_d2_submit(void *g_, int64_t n, const mb_gpu_d2task_t *task, const uint8_t *seq, int64_t l_seq)
{
	@autoreleasepool {
		MBGpuD2 *g = (__bridge MBGpuD2*)g_;
		MBGpuD2Job *job;
		int64_t i, groups;
		if (n == 0) return 0;
		job = [MBGpuD2Job new];
		job.g = g;
		id<MTLBuffer> tbuf = [g.device newBufferWithBytes:task length:n * sizeof(mb_gpu_d2task_t) options:MTLResourceStorageModeShared];
		id<MTLBuffer> sbuf = [g.device newBufferWithBytes:seq length:(l_seq > 0? l_seq : 1) options:MTLResourceStorageModeShared];
		id<MTLBuffer> obuf = [g.device newBufferWithLength:n * sizeof(uint32_t) options:MTLResourceStorageModeShared];
		uint32_t *ord = (uint32_t*)obuf.contents;
		for (i = 0; i < n; ++i) ord[i] = (uint32_t)i;
		@synchronized (g) {
			d2_sort_tasks = task;
			qsort(ord, n, sizeof(uint32_t), d2_cmp);
		}
		job.out = [g.device newBufferWithLength:n * MB_D2_OUT_N * sizeof(int32_t) options:MTLResourceStorageModeShared];
		id<MTLBuffer> counter = [g.device newBufferWithLength:4 options:MTLResourceStorageModeShared];
		*(uint32_t*)counter.contents = 0;
		groups = (n + D2_NT - 1) / D2_NT;
		if (groups > g.groups) groups = g.groups;
		mb_d2_params_t P = g.params;
		P.n_tasks = (uint32_t)n, P.pad = (uint32_t)(groups * D2_NT);
		job.cmd = [g.queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [job.cmd computeCommandEncoder];
		[enc setComputePipelineState:g.pipeline];
		[enc setBuffer:sbuf offset:0 atIndex:0];
		[enc setBuffer:tbuf offset:0 atIndex:1];
		[enc setBytes:&P length:sizeof(P) atIndex:2];
		[enc setBuffer:job.out offset:0 atIndex:3];
		[enc setBuffer:g.scratch offset:0 atIndex:4]; // tracked: Metal orders the jobs that write it
		[enc setBuffer:counter offset:0 atIndex:5];
		[enc setBuffer:obuf offset:0 atIndex:6];
		[enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
		[enc endEncoding];
		[job.cmd commit];
		return (__bridge_retained void*)job;
	}
}

const int32_t *mb_gpu_d2_wait(void *job_, double *gpu_sec)
{
	@autoreleasepool {
		MBGpuD2Job *job = (__bridge MBGpuD2Job*)job_;
		if (job == nil) return 0;
		[job.cmd waitUntilCompleted];
		if (job.cmd.error != nil) { fprintf(stderr, "[mb_gpu] %s\n", job.cmd.error.localizedDescription.UTF8String); return 0; }
		if (gpu_sec) *gpu_sec += job.cmd.GPUEndTime - job.cmd.GPUStartTime;
		return (const int32_t*)job.out.contents;
	}
}

void mb_gpu_d2_release(void *job_)
{
	@autoreleasepool {
		MBGpuD2Job *job = (__bridge_transfer MBGpuD2Job*)job_;
		if (job == nil) return;
		if (job.cmd.status < MTLCommandBufferStatusCompleted) [job.cmd waitUntilCompleted];
	}
}
