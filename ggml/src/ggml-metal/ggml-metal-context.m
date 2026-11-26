#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"
#import "ggml-metal-fusion.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>

#include <mach/mach_time.h>
#include <stdio.h>
#include <string.h>

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTLCommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8

struct ggml_metal_command_buffer {
    id<MTLCommandBuffer> obj;
};

// profiling (GGML_METAL_PROF=<file>, GGML_METAL_PROF_OPS=1): one JSON line per graph
#define GGML_METAL_PROF_MAX_KEYS 2048

struct ggml_metal_prof_ent {
    char   key[224];
    int    n;
    double us;
    double b_lo; // weight bytes read, lower bound (MUL_MAT_ID: the used experts of one token)
    double b_hi; // upper bound (MUL_MAT_ID: min(n_expert, n_used*n_tokens) experts)
};

static double ggml_metal_prof_now(void) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    return (double) mach_absolute_time()*tb.numer/tb.denom*1e-9;
}

static bool ggml_metal_prof_is_weight(const struct ggml_tensor * t) {
    const struct ggml_tensor * s = t->view_src ? t->view_src : t;
    return s->buffer && ggml_backend_buffer_get_usage(s->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static int ggml_metal_prof_ntok(const struct ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        if (t->op == GGML_OP_MUL_MAT && ggml_metal_prof_is_weight(t->src[0])) {
            return (int) t->src[1]->ne[1];
        }
    }
    return -1;
}

struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    ggml_metal_event_t ev_cpy;  // for async copies
    ggml_metal_event_t ev_sync; // destination completion signal

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_concurrency;
    bool use_graph_optimize;

    int debug_graph;

    struct ggml_metal_fusion_info * finfo;

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers

    // first node of each extra command buffer, then the end of the graph
    int cb_start[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for things like getting, setting and copying tensors
    NSMutableArray * cmd_bufs_ext;

    // buffers to release after async Metal operations complete
    // if Metal released them, it would do so on a Metal-internal thread without an autorelease pool, which could cause leaks
    NSMutableArray * buf_refs;

    // the last command buffer queued into the Metal queue with operations relevant to the current Metal backend
    id<MTLCommandBuffer> cmd_buf_last;

    // profiling
    FILE * prof_f;
    bool   prof_ops;
    bool   prof_ops_now; // this graph: per op (ntok <= prof_ops_max)
    int    prof_ops_max;
    int    prof_n;
    struct ggml_metal_prof_ent prof_ents[GGML_METAL_PROF_MAX_KEYS];

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;

    // the command buffers encode_async encodes into, and whether it commits them: cmd_bufs and true for the
    // live graph, pre_bufs and false while pre-encoding the next one
    struct ggml_metal_command_buffer * enc_bufs;
    bool enc_commit;

    // pre-encode (INK-10, on by default, GGML_METAL_PREENCODE=0 disables, 2 also logs every drop): after a graph is committed and it is the
    // same graph as the previous call, encode it once more into pre_bufs (not enqueued, so nothing on the queue
    // waits for them); the next graph_compute commits them if its fingerprint, n_cb and both generations match,
    // otherwise they are released uncommitted. encoding reads only graph metadata (shapes, strides, op params,
    // data pointers), never tensor values, so per-token inputs written after the pre-encode are seen by the GPU.
    // GGML_METAL_PREENCODE_CHECK=1 also keeps a deep fingerprint (all node, src and leaf metadata) and aborts if the
    // fast one matched while the deep one did not
    int  pre_mode;
    bool pre_check;
    bool pre_valid;
    struct ggml_metal_command_buffer pre_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];
    const struct ggml_cgraph * pre_gf;
    int      pre_n_cb;
    uint64_t pre_fp;
    uint64_t pre_fp_deep;
    uint64_t pre_bgen;   // ggml_metal_buffer_gen() at pre-encode
    uint64_t pre_ggen;   // graph_gen at pre-encode
    int64_t  pre_t_us;   // CPU time of the pending pre-encode

    uint64_t graph_gen;  // bumped by graph_optimize, i.e. every time the scheduler (re)allocates a graph
    const struct ggml_cgraph * opt_gf; // the graph graph_optimize saw last: only scheduler graphs are pre-encoded
    int      pre_n_nodes;
    const struct ggml_cgraph * last_gf;
    int      last_n_nodes;
    uint64_t last_ggen;

    // stats, printed on free
    int64_t n_pre_enc;
    int64_t n_pre_hit;
    int64_t n_pre_drop;
    int64_t t_pre_enc_us;
    int64_t t_pre_drop_us;
};

static void ggml_metal_pre_drop(ggml_metal_t ctx, const char * why) {
    if (!ctx->pre_valid) {
        return;
    }
    // never enqueued or committed: releasing them is all that's needed, the GPU never sees them
    for (int i = 0; i <= GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->pre_bufs[i].obj) {
            [ctx->pre_bufs[i].obj release];
            ctx->pre_bufs[i].obj = nil;
        }
    }
    ctx->pre_valid = false;
    ctx->n_pre_drop++;
    ctx->t_pre_drop_us += ctx->pre_t_us;
    if (ctx->pre_mode >= 2) {
        GGML_LOG_INFO("%s: pre-encode dropped (%s), %.2f ms wasted, totals: enc %lld hit %lld drop %lld\n", __func__, why,
                ctx->pre_t_us/1000.0, (long long) ctx->n_pre_enc, (long long) ctx->n_pre_hit, (long long) ctx->n_pre_drop);
    }
}

static inline uint64_t ggml_metal_fp_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

// fast fingerprint: graph and node identity, op, data pointers, shapes, strides, op params, src identity and data
static uint64_t ggml_metal_graph_fp(const struct ggml_cgraph * gf) {
    uint64_t h = ggml_metal_fp_mix(0xcbf29ce484222325ULL, (uint64_t) (uintptr_t) gf);
    h = ggml_metal_fp_mix(h, (uint64_t) gf->n_nodes);
    for (int i = 0; i < gf->n_nodes; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        h = ggml_metal_fp_mix(h, (uint64_t) (uintptr_t) t);
        h = ggml_metal_fp_mix(h, (uint64_t) (uintptr_t) t->data);
        h = ggml_metal_fp_mix(h, (uint64_t) t->op | ((uint64_t) t->type << 16));
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            h = ggml_metal_fp_mix(h, (uint64_t) t->ne[d] ^ ((uint64_t) t->nb[d] << 32));
        }
        const uint64_t * pp = (const uint64_t *) t->op_params;
        for (size_t k = 0; k < GGML_MAX_OP_PARAMS/sizeof(uint64_t); ++k) {
            h = ggml_metal_fp_mix(h, pp[k]);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const struct ggml_tensor * s = t->src[j];
            if (s) {
                h = ggml_metal_fp_mix(h, (uint64_t) (uintptr_t) s ^ ((uint64_t) j << 58));
                h = ggml_metal_fp_mix(h, (uint64_t) (uintptr_t) s->data);
            }
        }
    }
    return h;
}

// deep fingerprint (check mode): also every src's type/shape/strides/view and every leaf
static uint64_t ggml_metal_graph_fp_deep(const struct ggml_cgraph * gf) {
    uint64_t h = ggml_metal_graph_fp(gf);
    for (int i = 0; i < gf->n_nodes; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        h = ggml_metal_fp_mix(h, (uint64_t) t->flags);
        h = ggml_metal_fp_mix(h, (uint64_t) (uintptr_t) t->view_src ^ (uint64_t) t->view_offs);
        h = ggml_metal_fp_mix(h, (uint64_t) (uintptr_t) t->buffer);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const struct ggml_tensor * s = t->src[j];
            if (!s) {
                continue;
            }
            h = ggml_metal_fp_mix(h, (uint64_t) s->type ^ ((uint64_t) (uintptr_t) s->buffer << 8));
            for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                h = ggml_metal_fp_mix(h, (uint64_t) s->ne[d] ^ ((uint64_t) s->nb[d] << 32));
            }
            h = ggml_metal_fp_mix(h, (uint64_t) (uintptr_t) s->view_src ^ (uint64_t) s->view_offs);
        }
    }
    h = ggml_metal_fp_mix(h, (uint64_t) gf->n_leafs);
    for (int i = 0; i < gf->n_leafs; ++i) {
        const struct ggml_tensor * t = gf->leafs[i];
        h = ggml_metal_fp_mix(h, (uint64_t) (uintptr_t) t ^ (uint64_t) (uintptr_t) t->data);
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            h = ggml_metal_fp_mix(h, (uint64_t) t->ne[d] ^ ((uint64_t) t->nb[d] << 32));
        }
    }
    return h;
}

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

    @autoreleasepool {
#if TARGET_OS_OSX && !GGML_METAL_NDEBUG
        // Show all the Metal device instances in the system
        NSArray * devices = MTLCopyAllDevices();
        for (id<MTLDevice> device in devices) {
            GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
        }
        [devices release]; // since it was created by a *Copy* C method
#endif

        // init context
        ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

        id<MTLDevice> device = ggml_metal_device_get_obj(dev);

        GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

        // TODO: would it be better to have one queue for the backend and one queue for the device?
        //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
        //res->queue = [device newCommandQueue]; [TAG_QUEUE_PER_BACKEND]
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(dev);
        if (queue == nil) {
            GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
            free(res);
            return NULL;
        }

        res->dev = dev;
        res->lib = ggml_metal_device_get_library(dev);
        if (res->lib == NULL) {
            GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
            GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

            res->lib = ggml_metal_library_init(dev);
            if (res->lib == NULL) {
                GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

                free(res);

                return NULL;
            }
        }

        res->ev_cpy  = ggml_metal_device_event_init(dev);
        res->ev_sync = ggml_metal_device_event_init(dev);

        const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

        snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

        res->d_queue = dispatch_queue_create("ggml-metal", DISPATCH_QUEUE_CONCURRENT);

        res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;

        {
            const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
            res->debug_graph = val ? atoi(val) : 0;
        }

        res->use_graph_optimize = true;

        if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
            res->use_graph_optimize = false;
        }

        res->finfo = ggml_metal_device_get_fusion_info(dev);
        if (ggml_metal_fusion_info_stats(res->finfo)) {
            ggml_metal_fusion_info_labels_init(res->finfo);
            res->n_cb = 0;
        }

        GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, ggml_metal_fusion_info_enabled(res->finfo) ? "true" : "false");
        GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
        GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");

        res->prof_f   = NULL;
        res->prof_ops = false;
        res->prof_ops_now = false;
        res->prof_ops_max = 0;
        res->prof_n   = 0;
        {
            const char * val = getenv("GGML_METAL_PROF");
            if (val && *val) {
                res->prof_f = fopen(val, "a");
                if (res->prof_f) {
                    setvbuf(res->prof_f, NULL, _IOLBF, 0);
                    res->prof_ops = getenv("GGML_METAL_PROF_OPS") != NULL;
                    res->prof_ops_max = res->prof_ops ? atoi(getenv("GGML_METAL_PROF_OPS")) : 0;
                    if (res->prof_ops_max <= 0) {
                        res->prof_ops_max = 1 << 30;
                    }
                    if (res->prof_ops) {
                        res->n_cb = 0;
                    }
                    GGML_LOG_INFO("%s: profiling to %s (%s)\n", __func__, val, res->prof_ops ? "per op" : "per graph");
                }
            }
        }

        res->capture_compute = 0;
        res->capture_started = false;
        res->capture_scope = nil;

        {
            const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
            if (val) {
                res->capture_compute = atoi(val);
            }
        }

        res->has_error = false;

        res->gf = nil;
        res->encode_async = nil;
        for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
            res->cmd_bufs[i].obj = nil;
        }

        res->cmd_bufs_ext = [[NSMutableArray alloc] init];
        res->buf_refs     = [[NSMutableArray alloc] init];

        res->cmd_buf_last = nil;

        res->enc_bufs   = res->cmd_bufs;
        res->enc_commit = true;

        {
            const char * val = getenv("GGML_METAL_PREENCODE");
            res->pre_mode  = val ? atoi(val) : 1; // default on: INK-10 12-preset smoke, no model slower
            const char * chk = getenv("GGML_METAL_PREENCODE_CHECK");
            res->pre_check = chk && atoi(chk) != 0;
        }
        GGML_LOG_INFO("%s: use pre-encode     = %s%s\n", __func__, res->pre_mode ? "true" : "false", res->pre_check ? " (check)" : "");

        res->pipelines_ext = ggml_metal_pipelines_init();

        return res;
    }
}

void ggml_metal_free(ggml_metal_t ctx) {
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    if (ctx->pre_mode) {
        ggml_metal_pre_drop(ctx, "free");
        GGML_LOG_INFO("%s: pre-encode: %lld encoded, %lld committed, %lld dropped; CPU %.1f ms encoding, %.1f ms of it dropped\n", __func__,
                (long long) ctx->n_pre_enc, (long long) ctx->n_pre_hit, (long long) ctx->n_pre_drop,
                ctx->t_pre_enc_us/1000.0, ctx->t_pre_drop_us/1000.0);
    }

    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            [ctx->cmd_bufs[i].obj release];
        }
    }

    for (int i = 0; i < (int) ctx->cmd_bufs_ext.count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            [ctx->cmd_bufs_ext[i] release];
        }
    }

    [ctx->cmd_bufs_ext removeAllObjects];
    [ctx->cmd_bufs_ext release];

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
        [ctx->buf_refs release];
    }

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);

        const int n_fusions = ggml_metal_fusion_info_n_fusions(ctx->finfo);
        for (int i = 0; i < n_fusions; i++) {
            const uint64_t count = ggml_metal_fusion_info_count(ctx->finfo, i);
            if (count == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_metal_fusion_info_label(ctx->finfo, i), count);
        }
    }

    Block_release(ctx->encode_async);

    //[ctx->queue release]; // [TAG_QUEUE_PER_BACKEND]

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);
    ggml_metal_device_event_free(ctx->dev, ctx->ev_sync);

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    // wait for any backend operations to finish
    if (ctx->cmd_buf_last) {
        [ctx->cmd_buf_last waitUntilCompleted];
        ctx->cmd_buf_last = nil;
    }

    // check status of all command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, cb_idx, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }
                ctx->has_error = true;
                return;
            }
        }
    }

    // release any completed extra command buffers
    if (ctx->cmd_bufs_ext.count > 0) {
        for (size_t i = 0; i < ctx->cmd_bufs_ext.count; ++i) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, (int) i, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }

                // release this and all remaining command buffers before returning
                for (size_t j = i; j < ctx->cmd_bufs_ext.count; ++j) {
                    [ctx->cmd_bufs_ext[j] release];
                }
                [ctx->cmd_bufs_ext removeAllObjects];

                ctx->has_error = true;
                return;
            }

            [cmd_buf release];
        }

        [ctx->cmd_bufs_ext removeAllObjects];
    }

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
    }
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    @autoreleasepool {
        // wrap the source data into a Metal buffer
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
        if (bid_dst.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_dst.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:buf_src
                   sourceOffset:0
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs addObject:buf_src];
        [buf_src release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:data
                                                          length:size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
        if (bid_src.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_src.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:buf_dst
              destinationOffset:0
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs addObject:buf_dst];
        [buf_dst release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        id<MTLCommandQueue> dst_queue = ggml_metal_device_get_queue(ctx_dst->dev);
        id<MTLCommandBuffer> sync_cmd_buf = [dst_queue commandBuffer];

        ggml_metal_event_encode_signal(ctx_dst->ev_sync, sync_cmd_buf);

        [sync_cmd_buf commit];

        [ctx_dst->cmd_bufs_ext addObject:sync_cmd_buf];
        ctx_dst->cmd_buf_last = sync_cmd_buf;

        [sync_cmd_buf retain];

        // queue the copy operation into the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx_src->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        ggml_metal_event_encode_wait(ctx_dst->ev_sync, cmd_buf);
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:ggml_nbytes(src)];

        [encoder endEncoding];

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

        [cmd_buf commit];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx_src->cmd_bufs_ext addObject:cmd_buf];
        ctx_src->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        ggml_metal_pre_drop(ctx, "error");
        return GGML_STATUS_FAILED;
    }

    if (gf->n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const double prof_t0 = ctx->prof_f ? ggml_metal_prof_now() : 0.0;
    const int    prof_nt = ctx->prof_f ? ggml_metal_prof_ntok(gf) : -1;
    ctx->prof_ops_now = ctx->prof_ops && prof_nt <= ctx->prof_ops_max;

    // number of nodes encoded by the main thread before its command buffer is committed
    // big graphs (>= 6000 nodes, e.g. Inkling-2-Mini decode at 10.9k) take 25%: with 10% the GPU finished the first
    // command buffer before the extra thread had encoded the rest and idled ~2.8 ms per token (M1 Max). smaller graphs
    // (dense/MoE decode at 1.3k-3.8k nodes) keep 10%: they did not starve, and the later start only cost them 0.3-1.9% (INK-7)
    // GGML_METAL_N_MAIN=<n> overrides it: n >= 1 is a node count, 0 < n < 1 a fraction of the graph
    int n_main = MAX(64, (gf->n_nodes >= 6000 ? 0.25 : 0.1)*gf->n_nodes);
    {
        const char * env = getenv("GGML_METAL_N_MAIN");
        if (env) {
            const double v = atof(env);
            if (v > 0.0) {
                n_main = v < 1.0 ? (int) (v*gf->n_nodes) : (int) v;
                n_main = MAX(1, MIN(n_main, gf->n_nodes));
            }
        }
    }

    // number of threads in addition to the main thread
    const int n_cb = ctx->n_cb;

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_main nodes are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    @autoreleasepool {
        ctx->gf = gf;

        // the main thread encodes [0, cb_start[0]) and the extra command buffer i encodes [cb_start[i], cb_start[i + 1])
        // a fusion cannot span two command buffers, so each boundary moves to the end of the fusable group it falls
        // into and the encoders fuse the same nodes as with a single command buffer
        {
            const int n_rest   = gf->n_nodes - MIN(n_main, gf->n_nodes);
            const int n_per_cb = n_cb > 0 ? (n_rest + n_cb - 1) / n_cb : 0;

            int i = 0;
            for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
                const int target = MIN(n_main + cb_idx*n_per_cb, gf->n_nodes);
                while (i < target) {
                    i += ggml_metal_fusion_max(gf, i);
                }
                ctx->cb_start[cb_idx] = MIN(i, gf->n_nodes);
            }
            ctx->cb_start[n_cb] = gf->n_nodes;
        }

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                // create capture scope
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                const bool ok = [[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error];

                [descriptor release];

                if (!ok) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s' (did you set METAL_CAPTURE_ENABLED=1 ?)\n", __func__, [[error localizedDescription] UTF8String]);
                    [ctx->capture_scope release];
                    ctx->capture_scope = nil;
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // short-hand
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // pre-encode (INK-10): commit the buffers encoded at the end of the previous call if this is the same graph.
        // only graphs that came through the scheduler (graph_optimize saw them): the scheduler calls graph_optimize on
        // every (re)allocation, so an unchanged graph_gen means the graph was reused as is. the check before commit is
        // O(1); the full fingerprint (~0.5 ms at 10.9k nodes) is computed after the commit as a safety net
        const bool pre_allowed = ctx->pre_mode > 0 && !ctx->prof_ops_now && !use_capture && !ctx->capture_started && ctx->debug_graph == 0 &&
                gf == ctx->opt_gf && !ggml_metal_fusion_info_stats(ctx->finfo) && (ctx->abort_callback == NULL || n_cb < 2);

        bool hit = false;
        if (ctx->pre_valid) {
            // generations are checked here, before anything is enqueued: if any Metal buffer was allocated or freed
            // since the pre-encode (the free bumps the generation before its MTLBuffers are released), drop
            hit = pre_allowed && gf == ctx->pre_gf && gf->n_nodes == ctx->pre_n_nodes && n_cb == ctx->pre_n_cb &&
                  ggml_metal_buffer_gen() == ctx->pre_bgen && ctx->graph_gen == ctx->pre_ggen;
            if (!hit) {
                ggml_metal_pre_drop(ctx, !pre_allowed ? "not allowed" : gf != ctx->pre_gf || gf->n_nodes != ctx->pre_n_nodes ? "graph" :
                        n_cb != ctx->pre_n_cb ? "n_cb" : ctx->graph_gen != ctx->pre_ggen ? "realloc" : "buffer gen");
            }
        }

        if (hit) {
            for (int i = 0; i <= n_cb; ++i) {
                if (ctx->cmd_bufs[i].obj) {
                    [ctx->cmd_bufs[i].obj release];
                }
                ctx->cmd_bufs[i].obj = ctx->pre_bufs[i].obj;
                ctx->pre_bufs[i].obj = nil;
            }
            ctx->pre_valid = false;
            ctx->n_pre_hit++;

            // same order as the normal path: the main thread's buffer first, then the extra ones
            [ctx->cmd_bufs[n_cb].obj commit];
            ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;
            for (int i = 0; i < n_cb; ++i) {
                [ctx->cmd_bufs[i].obj commit];
                ctx->cmd_buf_last = ctx->cmd_bufs[i].obj;
            }

            // safety net, off the critical path: the graph must be exactly the one that was pre-encoded
            const int64_t t_fp0 = ggml_time_us();
            if (ggml_metal_graph_fp(gf) != ctx->pre_fp) {
                GGML_ABORT("%s: pre-encode: the graph changed without a reallocation (fast fingerprint)\n", __func__);
            }
            if (ctx->pre_check && ggml_metal_graph_fp_deep(gf) != ctx->pre_fp_deep) {
                GGML_ABORT("%s: pre-encode check: the graph changed without a reallocation (deep fingerprint)\n", __func__);
            }
            if (ctx->pre_mode >= 3) {
                static int64_t n_fp = 0, t_fp = 0;
                t_fp += ggml_time_us() - t_fp0;
                if (++n_fp % 100 == 0) {
                    GGML_LOG_INFO("%s: pre-encode fingerprint (after commit): %d nodes, mean %.1f us over %lld calls\n", __func__, gf->n_nodes, (double) t_fp/n_fp, (long long) n_fp);
                }
            }
        } else {

            // the main thread commits the first few commands immediately
            // cmd_buf[n_cb]
            {
                id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];

                if (ctx->cmd_bufs[n_cb].obj) {
                    [ctx->cmd_bufs[n_cb].obj release];
                }
                ctx->cmd_bufs[n_cb].obj = cmd_buf;

                [cmd_buf enqueue];

                ctx->encode_async(n_cb);
            }

            // remember the command buffer for the next iteration
            ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;

            // prepare the rest of the command buffers asynchronously (optional)
            // cmd_buf[0.. n_cb)
            for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
                id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];

                if (ctx->cmd_bufs[cb_idx].obj) {
                    [ctx->cmd_bufs[cb_idx].obj release];
                }
                ctx->cmd_bufs[cb_idx].obj = cmd_buf;

                // always enqueue the first two command buffers
                // enqueue all of the command buffers if we don't need to abort
                if (cb_idx < 2 || ctx->abort_callback == NULL) {
                    [cmd_buf enqueue];

                    // update the pointer to the last queued command buffer
                    // this is needed to implement synchronize()
                    ctx->cmd_buf_last = cmd_buf;
                }
            }

            dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);
        }

        // pre-encode the next call: after a hit, or when this graph is the same as the previous call's (a reuse streak).
        // encoded sequentially on this thread while the GPU runs this graph: no encode runs concurrently with another
        // and nothing else touches ctx meanwhile (set/get_tensor_async run on the caller's thread, after we return)
        if (pre_allowed && (hit || (gf == ctx->last_gf && gf->n_nodes == ctx->last_n_nodes && ctx->graph_gen == ctx->last_ggen))) {
            const int64_t t0 = ggml_time_us();
            for (int i = 0; i <= n_cb; ++i) {
                id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];
                ctx->pre_bufs[i].obj = cmd_buf;
            }
            ctx->enc_bufs   = ctx->pre_bufs;
            ctx->enc_commit = false;
            ctx->encode_async(n_cb);
            for (int i = 0; i < n_cb; ++i) {
                ctx->encode_async(i);
            }
            ctx->enc_bufs   = ctx->cmd_bufs;
            ctx->enc_commit = true;

            ctx->pre_valid   = true;
            ctx->pre_gf      = gf;
            ctx->pre_n_cb    = n_cb;
            ctx->pre_fp      = ggml_metal_graph_fp(gf);
            ctx->pre_n_nodes = gf->n_nodes;
            ctx->pre_fp_deep = ctx->pre_check ? ggml_metal_graph_fp_deep(gf) : 0;
            ctx->pre_bgen    = ggml_metal_buffer_gen();
            ctx->pre_ggen    = ctx->graph_gen;
            ctx->pre_t_us    = ggml_time_us() - t0;
            ctx->n_pre_enc++;
            ctx->t_pre_enc_us += ctx->pre_t_us;
        }
        ctx->last_gf   = pre_allowed ? gf : NULL;
        ctx->last_ggen = ctx->graph_gen;
        ctx->last_n_nodes = gf->n_nodes;

        if (ctx->prof_f) {
            const double t_enc = ggml_metal_prof_now();
            double g0 = 1e30, g1 = 0.0, busy = 0.0;
            for (int i = 0; i <= n_cb; ++i) {
                id<MTLCommandBuffer> cb = ctx->cmd_bufs[i].obj;
                if (!cb || [cb status] < MTLCommandBufferStatusCommitted) {
                    continue;
                }
                [cb waitUntilCompleted];
                g0    = MIN(g0, [cb GPUStartTime]);
                g1    = MAX(g1, [cb GPUEndTime]);
                busy += [cb GPUEndTime] - [cb GPUStartTime];
            }
            const double t_done = ggml_metal_prof_now();
            const int ntok = prof_nt;
            if (!ctx->prof_ops_now) {
                fprintf(ctx->prof_f, "{\"m\":\"g\",\"nodes\":%d,\"ntok\":%d,\"n_cb\":%d,\"enc_us\":%.1f,\"q_us\":%.1f,\"gpu_us\":%.1f,\"busy_us\":%.1f,\"wait_us\":%.1f,\"tail_us\":%.1f,\"wall_us\":%.1f}\n",
                        gf->n_nodes, ntok, n_cb, (t_enc - prof_t0)*1e6, (g0 - prof_t0)*1e6, (g1 - g0)*1e6, busy*1e6,
                        (t_done - t_enc)*1e6, (t_done - g1)*1e6, (t_done - prof_t0)*1e6);
            } else {
                double sum = 0.0;
                for (int i = 0; i < ctx->prof_n; ++i) {
                    sum += ctx->prof_ents[i].us;
                }
                fprintf(ctx->prof_f, "{\"m\":\"ops\",\"nodes\":%d,\"ntok\":%d,\"sum_us\":%.1f,\"wall_us\":%.1f,\"ops\":{", gf->n_nodes, ntok, sum, (t_done - prof_t0)*1e6);
                for (int i = 0; i < ctx->prof_n; ++i) {
                    const struct ggml_metal_prof_ent * e = &ctx->prof_ents[i];
                    fprintf(ctx->prof_f, "%s\"%s\":[%d,%.2f,%.0f,%.0f]", i ? "," : "", e->key, e->n, e->us, e->b_lo, e->b_hi);
                }
                fprintf(ctx->prof_f, "}}\n");
            }
            ctx->prof_n = 0;
        }

        // for debugging: block until graph is computed
        //[ctx->cmd_buf_last waitUntilCompleted];

        // enter here only when capturing in order to wait for all computation to finish
        // otherwise, we leave the graph to compute asynchronously
        if (use_capture && ctx->capture_started) {
            enum ggml_status res = GGML_STATUS_SUCCESS;

            // wait for completion and check status of each command buffer
            // needed to detect if the device ran out-of-memory for example (#1881)
            {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[n_cb].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, n_cb, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    res = GGML_STATUS_FAILED;
                }
            }

            for (int i = 0; i < n_cb && res == GGML_STATUS_SUCCESS; ++i) {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[i].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, i, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }
                    res = GGML_STATUS_FAILED;
                    break;
                }

                id<MTLCommandBuffer> next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : nil);
                if (!next_buffer) {
                    continue;
                }

                const bool next_queued = ([next_buffer status] != MTLCommandBufferStatusNotEnqueued);
                if (next_queued) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted", __func__, i);
                    res = GGML_STATUS_ABORTED;
                    break;
                }

                [next_buffer commit];
            }

            [ctx->capture_scope endScope];
            [[MTLCaptureManager sharedCaptureManager] stopCapture];

            [ctx->capture_scope release];
            ctx->capture_scope = nil;

            ctx->capture_started = false;

            if (res != GGML_STATUS_SUCCESS) {
                return res;
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    // called by the scheduler on every graph (re)allocation: buffers encoded for an earlier allocation are stale
    ctx->graph_gen++;
    ctx->opt_gf = gf;
    ggml_metal_pre_drop(ctx, "realloc");

    //const int64_t t_start = ggml_time_us();

    if (ctx->use_graph_optimize) {
        ggml_graph_optimize(gf);
    }

    //printf("%s: graph optimize took %.3f ms\n", __func__, (ggml_time_us() - t_start) / 1000.0);
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_signal(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_wait(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    ggml_metal_pre_drop(ctx, "set_n_cb");

    // GGML_METAL_N_CB=<n> overrides the number of extra command buffers the caller asks for
    {
        const char * env = getenv("GGML_METAL_N_CB");
        if (env && *env) {
            n_cb = MAX(0, atoi(env));
        }
    }

    // when fusion stats are collected the graph must be encoded by a single thread so the
    // counters are race-free; override whatever the caller requested
    if (ggml_metal_fusion_info_stats(ctx->finfo) || ctx->prof_ops) {
        n_cb = 0;
    }

    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    ctx->encode_async = Block_copy(^(size_t iter) {
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        int idx_start = 0;
        int idx_end   = ctx->cb_start[0];

        if (cb_idx < n_cb_l) {
            idx_start = ctx->cb_start[cb_idx];
            idx_end   = ctx->cb_start[cb_idx + 1];
        }

        id<MTLCommandBuffer> cmd_buf = ctx->enc_bufs[cb_idx].obj;

        ggml_metal_op_t ctx_op = ggml_metal_op_init(
            ctx->dev,
            cmd_buf,
            ctx->gf,
            ctx->finfo,
            idx_start,
            idx_end,
            ctx->use_concurrency,
            ctx->capture_compute == 0,
            ctx->debug_graph);

        if (ctx->prof_ops_now && ctx->prof_f) {
            // one command buffer per encoded node group, each waited for: GPU time per op group without overlap
            id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
            ggml_metal_op_end_encoder(ctx_op);

            // the main command buffer was enqueued before this block: commit it (empty) now, otherwise every
            // command buffer created here queues behind it and waitUntilCompleted never returns
            [cmd_buf commit];

            for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
                const struct ggml_tensor * n0 = ggml_metal_op_node(ctx_op, idx);
                if ((n0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                int    res = 0;
                double us  = 0.0;
                ggml_metal_prof_last_pipeline = NULL;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    ggml_metal_op_begin_encoder(ctx_op, cb);
                    res = ggml_metal_op_encode(ctx_op, idx);
                    ggml_metal_op_end_encoder(ctx_op);
                    [cb commit];
                    [cb waitUntilCompleted];
                    us = ([cb GPUEndTime] - [cb GPUStartTime])*1e6;
                }
                if (res == 0) {
                    break;
                }

                const struct ggml_tensor * nl = ggml_metal_op_node(ctx_op, idx + res - 1);
                char key[224];
                double b_lo = 0.0, b_hi = 0.0;
                if (res == 1) {
                    int k = snprintf(key, sizeof(key), "%s", ggml_op_desc(n0));
                    if (n0->op == GGML_OP_MUL_MAT || n0->op == GGML_OP_MUL_MAT_ID || n0->op == GGML_OP_GET_ROWS) {
                        const bool w = ggml_metal_prof_is_weight(n0->src[0]);
                        snprintf(key + k, sizeof(key) - k, " %s%s", ggml_type_name(n0->src[0]->type), w ? " w" : "");
                        if (w && n0->op == GGML_OP_MUL_MAT) {
                            b_lo = b_hi = (double) ggml_nbytes(n0->src[0]);
                        }
                        if (w && n0->op == GGML_OP_MUL_MAT_ID) {
                            const double per = (double) ggml_nbytes(n0->src[0]) / n0->src[0]->ne[2];
                            const int64_t used = n0->src[2]->ne[0], ntk = n0->src[2]->ne[1];
                            b_lo = per*used;
                            b_hi = per*MIN(n0->src[0]->ne[2], used*ntk);
                        }
                    } else if (n0->op == GGML_OP_FLASH_ATTN_EXT) {
                        snprintf(key + k, sizeof(key) - k, " %s", ggml_type_name(n0->src[1]->type));
                    }
                } else {
                    snprintf(key, sizeof(key), "F%d %s..%s", res, ggml_op_desc(n0), ggml_op_desc(nl));
                }
                // INK-14: shape of a MUL_MAT / MUL_MAT_ID and the kernel that ran last in the group
                {
                    const size_t k = strlen(key);
                    if (n0->op == GGML_OP_MUL_MAT || n0->op == GGML_OP_MUL_MAT_ID) {
                        snprintf(key + k, sizeof(key) - k, " [%lld,%lld]x[%lld,%lld,%lld]", (long long) n0->src[0]->ne[0], (long long) n0->src[0]->ne[1],
                                (long long) n0->src[1]->ne[1], (long long) n0->src[1]->ne[2], (long long) n0->src[1]->ne[3]);
                    } else if (res == 1) {
                        snprintf(key + k, sizeof(key) - k, " [%lld,%lld,%lld]", (long long) n0->ne[0], (long long) n0->ne[1], (long long) n0->ne[2]);
                    }
                    const size_t k2 = strlen(key);
                    snprintf(key + k2, sizeof(key) - k2, " | %s", ggml_metal_prof_last_pipeline ? ggml_metal_prof_last_pipeline : "-");
                }

                int e = 0;
                while (e < ctx->prof_n && strcmp(ctx->prof_ents[e].key, key) != 0) {
                    e++;
                }
                if (e == ctx->prof_n && e < GGML_METAL_PROF_MAX_KEYS) {
                    memset(&ctx->prof_ents[e], 0, sizeof(ctx->prof_ents[e]));
                    snprintf(ctx->prof_ents[e].key, sizeof(ctx->prof_ents[e].key), "%s", key);
                    ctx->prof_n++;
                }
                if (e < ctx->prof_n) {
                    ctx->prof_ents[e].n    += 1;
                    ctx->prof_ents[e].us   += us;
                    ctx->prof_ents[e].b_lo += b_lo;
                    ctx->prof_ents[e].b_hi += b_hi;
                }

                idx += res - 1;
            }
        } else {
            for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
                const int res = ggml_metal_op_encode(ctx_op, idx);
                if (res == 0) {
                    break;
                }

                idx += res - 1;
            }
        }

        const bool committed = ctx->prof_ops_now && ctx->prof_f;

        ggml_metal_op_free(ctx_op);

        if (ctx->enc_commit && !committed && (cb_idx < 2 || ctx->abort_callback == NULL)) {
            [cmd_buf commit];
        }
    });
}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ggml_metal_pre_drop(ctx, "abort callback");

    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}
