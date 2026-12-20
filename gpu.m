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
