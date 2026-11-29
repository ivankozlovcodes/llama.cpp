#include "ggml-metal-fusion.h"

#include "ggml-metal-common.h"
#include "ggml-metal-device.h"

#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<ggml_op> ggml_metal_fusion_filter_ops(const std::vector<ggml_op> & ops_all) {
    std::vector<ggml_op> ops;

    for (ggml_op op : ops_all) {
        if (!ggml_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct ggml_metal_fusion {
    ggml_metal_fusion_id id;

    std::vector<ggml_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<ggml_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + ggml_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of ggml_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct ggml_metal_fusion   * fusion,
                  const struct ggml_tensor * const * nodes,
                  const struct ggml_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        ggml_metal_fusion_mode       mode);

    ggml_metal_fusion(
            ggml_metal_fusion_id id,
            const std::vector<ggml_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct ggml_metal_fusion   * fusion,
                          const struct ggml_tensor * const * nodes,
                          const struct ggml_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                ggml_metal_fusion_mode       mode))
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
}

// ---- helpers -------------------------------------------------------------

// true if two tensors live in the same Metal buffer
static bool ggml_metal_fusion_same_buffer(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) {
        return false;
    }

    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    ggml_metal_buffer_t ca = (ggml_metal_buffer_t) ba->context;
    ggml_metal_buffer_t cb = (ggml_metal_buffer_t) bb->context;

    return ggml_metal_buffer_get_id(ca, a).metal == ggml_metal_buffer_get_id(cb, b).metal;
}

// true if the memory of two tensors overlaps in the same Metal buffer
static bool ggml_metal_fusion_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    const ggml_metal_buffer_id bid_a = ggml_metal_buffer_get_id((ggml_metal_buffer_t) ba->context, a);
    const ggml_metal_buffer_id bid_b = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bb->context, b);

    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    return bid_a.offs <= bid_b.offs
        ? bid_b.offs - bid_a.offs < ggml_nbytes(a)
        : bid_a.offs - bid_b.offs < ggml_nbytes(b);
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width, be contiguous rows, and the fused outputs must stay F32
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    GGML_ASSERT(fusion->ops.size() >= 2);

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        // MUL/ADD are commutative, the previous node can be either operand
        const ggml_tensor * src = nodes[j]->src[0] == nodes[j - 1] ? nodes[j]->src[1] : nodes[j]->src[0];

        // the weight/bias must have the same row width as the norm input
        if (src->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(src)) {
            return false;
        }

        if (nodes[j]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    return true;
}

// SSM_CONV + UNARY (silu)
static bool ggml_metal_fusion_check_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * un   = nodes[1];

    if (conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY || un->src[0] != conv || un->src[1]) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout
// (and, in FULL mode, live in the same Metal buffer)
static bool ggml_metal_fusion_check_add_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!ggml_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (mode == GGML_METAL_FUSION_FULL) {
            if (!ggml_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1])) {
                return false;
            }
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
// mirrors ggml_metal_op_can_fuse_gdn_cache (PR #25788). the gdn output has other consumers (the
// attn scores view), so unlike the other patterns this is not an elision chain: the structural
// checks live entirely in this callback (unsafe = true).
static bool ggml_metal_fusion_check_gdn_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gdn = nodes[0];
    const ggml_tensor * cpy = nodes[1];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = ggml_get_op_params_i32(gdn, 0);
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const ggml_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if (dst->type != GGML_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != ggml_row_size(GGML_TYPE_F32, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the cache must be allocated so the kernel can write straight to its buffer
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

// MUL + SIN + SQR + MUL + ADD (snake activation)
static bool ggml_metal_fusion_check_snake(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * mul0     = nodes[0];
    const ggml_tensor * sin_node = nodes[1];
    const ggml_tensor * sqr      = nodes[2];
    const ggml_tensor * mul1     = nodes[3];
    const ggml_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

#define GGML_METAL_TOPK_MOE_MAX_EXPERTS 1024

static const std::vector<ggml_op> ops_topk_moe = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sp = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sp_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sig = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sig_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static bool ggml_metal_fusion_check_topk_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() >= 3);
    GGML_UNUSED(nodes);

    const int n_ops = (int) fusion->ops.size();

    bool with_norm = false;
    for (int j = 0; j < n_ops; ++j) {
        with_norm |= fusion->ops[j] == GGML_OP_SUM_ROWS;
    }
    const bool with_scale = fusion->ops[n_ops - 1] == GGML_OP_SCALE;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const ggml_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != GGML_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * first = gf->nodes[raw_start];
    const ggml_tensor * out   = gf->nodes[raw_end];

    // the unary chains start at the sigmoid or the softplus node and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const bool with_sp    = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS;
    const bool with_sig   = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID;

    if (with_unary && !with_sp && !with_sig) {
        return false;
    }

    const ggml_tensor * probs;          // the scoring output
    const ggml_tensor * scores;         // the node the argsort ranks (adds the bias for the unary chains)
    const ggml_tensor * probs_reshaped;
    const ggml_tensor * argsort;
    const ggml_tensor * ids;
    const ggml_tensor * get_rows;
    const ggml_tensor * logits = first->src[0];
    int ids_off;

    if (with_unary) {
        // the softplus chains add a SQRT node, the sigmoid chains start at the sigmoid node
        const int base = with_sp ? 1 : 0;

        probs          = gf->nodes[raw_start + base + 0];
        probs_reshaped = gf->nodes[raw_start + base + 1];
        scores         = gf->nodes[raw_start + base + 2];
        argsort        = gf->nodes[raw_start + base + 3];
        ids            = gf->nodes[raw_start + base + 4];
        get_rows       = gf->nodes[raw_start + base + 5];
        ids_off        = base + 4;

        if (scores->op != GGML_OP_ADD || scores->src[0] != probs ||
            (with_sp && (probs->op != GGML_OP_SQRT || probs->src[0] != first))) {
            return false;
        }

        // the selection bias is a per-expert vector shared by all rows
        const ggml_tensor * bias = scores->src[1];
        if (bias->type != GGML_TYPE_F32 || scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != probs->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    } else {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;

        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) first->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) first->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || first->src[1] || first->src[2]) {
            return false;
        }
    }

    if (logits->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(out) ||
        ids->nb[0] != ggml_type_size(GGML_TYPE_I32) ||
        ids->nb[1] != ggml_type_size(GGML_TYPE_I32) * n_expert) {
        return false;
    }

    // the top-k gathers the unbiased scores, the argsort ranks the biased ones
    if (probs_reshaped->src[0] != probs || argsort->src[0] != scores ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const int norm_off = with_unary ? 6 + (with_sp ? 1 : 0) : 5;

        const ggml_tensor * weights_reshaped = gf->nodes[raw_start + norm_off + 0];
        const ggml_tensor * sum_rows         = gf->nodes[raw_start + norm_off + 1];
        const ggml_tensor * denom            = gf->nodes[raw_start + norm_off + 2];
        const ggml_tensor * div              = gf->nodes[raw_start + norm_off + 3];
        const ggml_tensor * out_reshaped     = gf->nodes[raw_start + norm_off + 4];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            denom->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != denom ||
            out_reshaped->src[0] != div) {
            return false;
        }

        // the kernel applies the sum adjustment as a lower clamp or an additive bias, never a scale
        if (denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) != 1.0f) {
            return false;
        }

        if (with_scale && out->src[0] != out_reshaped) {
            return false;
        }
    } else if (with_scale && out->src[0] != get_rows) {
        return false;
    }

    const int outputs[2] = { raw_start + ids_off, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data) {
            return false;
        }
    }

    return true;
}

#define GGML_METAL_MOE_REDUCE_MAX_EXPERTS 8

struct ggml_metal_moe_reduce_match {
    const ggml_tensor * experts;
    const ggml_tensor * weights;
    const ggml_tensor * dst;
    int node_count;
};

static bool ggml_metal_fusion_match_moe_reduce(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops_all,
        ggml_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const ggml_tensor * mul = gf->nodes[node_idx];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return false;
    }

    // MUL, then one VIEW per expert, then one ADD per additional expert
    const int raw_count     = (int) ops_all.size();
    const int n_expert_used = raw_count / 2;

    if (n_expert_used < 2 || n_expert_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used) {
        return false;
    }

    int n_views = 0;
    while (node_idx + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != GGML_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const ggml_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const ggml_tensor * view = gf->nodes[node_idx + i];
        if (view->view_src != mul || view->src[0] != mul ||
            view->view_offs != (size_t) (i - 1) * mul->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    const ggml_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const ggml_tensor * add = gf->nodes[node_idx + n_expert_used + j];
        const ggml_tensor * rhs = gf->nodes[node_idx + j + 1];
        const ggml_tensor * lhs = j == 1 ? gf->nodes[node_idx + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool ggml_metal_fusion_check_moe_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);

    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx], fusion->ops_all, &match)) {
        return false;
    }

    if ((int) fusion->ops.size() != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !match.dst->data) {
            return false;
        }

        // the fused kernel reads experts and weights while writing dst, so dst must not overlap either input
        if (ggml_metal_fusion_overlap(match.dst, match.experts) || ggml_metal_fusion_overlap(match.dst, match.weights)) {
            return false;
        }
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_operand(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    if (add->op != GGML_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && !ggml_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_residual(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    const ggml_tensor * res = ggml_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && ggml_are_same_shape(res, mm) &&
        ggml_is_contiguous(res) && ggml_is_contiguous(mm) && ggml_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA store, which the sum may overlap only in place
static bool ggml_metal_fusion_check_mul_mat_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * add = nodes[1];

    if (ggml_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const ggml_tensor * res = ggml_metal_mul_mat_add_residual(mm, add);

    if (res == nullptr || !ggml_metal_op_mul_mat_use_mma(mm)) {
        return false;
    }

    return !ggml_metal_fusion_overlap(add, mm->src[0]) && !ggml_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !ggml_metal_fusion_overlap(add, res));
}

// ---- patterns ------------------------------------------------------------

static const std::vector<ggml_op> ops_norm_mul         = { GGML_OP_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_add     = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_norm_scale       = { GGML_OP_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_mul     = { GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_add = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_rms_norm_scale   = { GGML_OP_RMS_NORM, GGML_OP_SCALE };

static const std::vector<ggml_op> ops_add_2 = { GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_3 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_4 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_5 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_6 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_7 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };

static const std::vector<ggml_op> ops_ssm_conv_silu = { GGML_OP_SSM_CONV, GGML_OP_UNARY };

static const std::vector<ggml_op> ops_moe_reduce_2 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_3 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_4 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_5 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_6 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_7 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_8 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static const std::vector<ggml_op> ops_mul_mat_add = { GGML_OP_MUL_MAT, GGML_OP_ADD };

// ---- Inkling 2 glue chains (ported from the CUDA fusions of realugbun/llama.cpp, branch inkling2-speed) ----

// GGML_METAL_NO_INK_FUSE=all, or a comma list of clip,conv,dyn,ctrl,situ,relbias,mix,escale: turn those Inkling fusions off
// (for A/B and for checking each fusion against the unfused graph); the stock fusions are not affected
static bool ggml_metal_ink_fuse_off(const char * name) {
    static const char * env = getenv("GGML_METAL_NO_INK_FUSE");
    if (!env) {
        return false;
    }
    if (strcmp(env, "all") == 0) {
        return true;
    }
    const size_t n = strlen(name);
    for (const char * p = env; (p = strstr(p, name)) != nullptr; p += n) {
        if ((p == env || p[-1] == ',') && (p[n] == '\0' || p[n] == ',')) {
            return true;
        }
    }
    return false;
}

// INK-9: the NVFP4 per-expert scale of build_lora_mm_id, res = mul_mat_id(w, x, ids) * get_rows(repeat(w_s), ids),
// applied in the store of the mat-vec (kernel_mul_mv_id_nvfp4_f32_ws): dst = sum * w_s[expert], the same single f32
// multiply the MUL does, so the result is bit-identical. Only the mat-vec path (fewer than 32 tokens) is fused.
static const std::vector<ggml_op> ops_exp_scale = { GGML_OP_MUL_MAT_ID, GGML_OP_REPEAT, GGML_OP_GET_ROWS, GGML_OP_MUL };

static bool ggml_metal_fusion_check_exp_scale(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_ink_fuse_off("escale")) {
        return false;
    }
    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * rep = nodes[1];
    const ggml_tensor * gr  = nodes[2];
    const ggml_tensor * mul = nodes[3];
    const ggml_tensor * s   = rep->src[0]; // w_s reshaped to [1, n_expert, 1, 1]
    if (mm->src[0]->type != GGML_TYPE_NVFP4 || mm->src[1]->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        ggml_metal_op_mul_mat_id_use_mm(mm, true)) {
        return false;
    }
    if (s == nullptr || s->type != GGML_TYPE_F32 || s->ne[0] != 1 || s->ne[1] != mm->src[0]->ne[2] || s->ne[2] != 1 || s->ne[3] != 1 ||
        s->nb[1] != sizeof(float) || !ggml_is_contiguous(s)) {
        return false;
    }
    if (rep->type != GGML_TYPE_F32 || rep->ne[0] != 1 || rep->ne[1] != s->ne[1] || rep->ne[3] != 1) {
        return false;
    }
    if (gr->src[0] != rep || gr->src[1] != mm->src[2] || gr->type != GGML_TYPE_F32 ||
        gr->ne[0] != 1 || gr->ne[1] != mm->ne[1] || gr->ne[2] != mm->ne[2] || gr->ne[3] != 1) {
        return false;
    }
    if (mul->src[0] != mm || mul->src[1] != gr || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, mm) ||
        !ggml_is_contiguous(mul) || !ggml_is_contiguous(mm)) {
        return false;
    }
    int outputs[1] = { node_idxs[idx + 3] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 4, fusion->ops.data(), outputs, 1)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        // the kernel reads src0, src1, ids and w_s while it writes mul
        const ggml_tensor * rd[] = { mm->src[0], mm->src[1], mm->src[2], s };
        for (const ggml_tensor * t : rd) {
            if (ggml_metal_fusion_overlap(mul, t)) {
                return false;
            }
        }
    }
    return true;
}

// the raw node range of a chain, without the views of tensors computed before it (they only name memory)
static bool ggml_metal_fusion_can_fuse_raw(const ggml_cgraph * gf, int j0, int j1, const int * outputs, int n_outputs) {
    std::vector<int>     raw;
    std::vector<ggml_op> raw_ops;
    for (int j = j0; j <= j1; ++j) {
        const ggml_tensor * t = gf->nodes[j];
        if (ggml_op_is_empty(t->op)) {
            const ggml_tensor * v = t->view_src ? t->view_src : t->src[0];
            bool inside = false;
            for (int k = j0; k < j && v; ++k) {
                if (gf->nodes[k] == v) { inside = true; break; }
            }
            if (!inside) {
                continue;
            }
        }
        raw.push_back(j);
        raw_ops.push_back(t->op);
    }
    return ggml_can_fuse_subgraph_ext(gf, raw.data(), (int) raw.size(), raw_ops.data(), outputs, n_outputs);
}

static const std::vector<ggml_op> ops_conv_state = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_conv_state_res = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_ADD
};

// x = concat(past, cur^T, 0); cell <- x[n_t:, :]; y = (r + ssm_conv(x, w))*s0 + s1 [; res + y]
static bool ggml_metal_fusion_check_conv_state(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_ink_fuse_off("conv")) {
        return false;
    }
    const bool has_res = fusion->ops.size() == 6;
    const ggml_tensor * x    = nodes[0];
    const ggml_tensor * cpy  = nodes[1];
    const ggml_tensor * conv = nodes[2];
    const ggml_tensor * add  = nodes[3];
    const ggml_tensor * scl  = nodes[4];

    if (conv->src[0] != x || scl->src[0] != add || ggml_get_op_params_i32(x, 0) != 0) {
        return false;
    }
    const ggml_tensor * last = cpy->src[0];
    if (!last || (last->view_src != x && last != x)) {
        return false;
    }
    // add(r, reshape(conv))
    const ggml_tensor * cv = add->src[1];
    while (cv && cv != conv && ggml_op_is_empty(cv->op)) cv = cv->src[0];
    if (cv != conv) {
        return false;
    }
    const ggml_tensor * r    = add->src[0];
    const ggml_tensor * past = x->src[0];
    const ggml_tensor * cur  = x->src[1];
    const ggml_tensor * w    = conv->src[1];

    const int64_t d   = w->ne[0];
    const int64_t n_c = x->ne[1];
    const int64_t n_s = x->ne[2];
    const int64_t n_t = conv->ne[1];

    if (x->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || cur->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        r->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32 || scl->type != GGML_TYPE_F32 ||
        d < 2 || d > 8 || x->ne[0] != d - 1 + n_t || x->ne[3] != 1 || past->ne[0] != d - 1 || cur->ne[0] != n_t ||
        w->ne[1] != n_c || w->nb[0] != sizeof(float) || past->nb[0] != sizeof(float) ||
        last->ne[0] != d - 1 || last->ne[1] != n_c || last->ne[2] != n_s ||
        ggml_nelements(cpy) != (d - 1)*n_c*n_s || cpy->nb[0] != sizeof(float) || !ggml_is_contiguous_rows(cpy) ||
        cpy->ne[0] != (d - 1)*n_c ||
        !ggml_is_contiguous(r) || ggml_nelements(r) != n_c*n_t*n_s || !ggml_is_contiguous(scl) || ggml_nelements(scl) != n_c*n_t*n_s) {
        return false;
    }
    const ggml_tensor * dst = scl;
    const ggml_tensor * res = nullptr;
    if (has_res) {
        const ggml_tensor * a2 = nodes[5];
        if (a2->src[1] != scl || a2->type != GGML_TYPE_F32 || !ggml_is_contiguous(a2) || !ggml_are_same_shape(a2->src[0], scl) ||
            !ggml_is_contiguous(a2->src[0])) {
            return false;
        }
        res = a2->src[0];
        dst = a2;
    }
    // the views inside the chain (the state view, the reshaped conv) are part of it: check the raw node range
    int outputs[2] = { node_idxs[idx + 1], node_idxs[idx + (int) fusion->ops.size() - 1] };
    if (!ggml_metal_fusion_can_fuse_raw(gf, node_idxs[idx], outputs[1], outputs, 2)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        // the cell is written by one thread per channel while others read the inputs: keep it disjoint
        if (ggml_metal_fusion_overlap(cpy, past) || ggml_metal_fusion_overlap(cpy, cur) || ggml_metal_fusion_overlap(cpy, r) ||
            ggml_metal_fusion_overlap(cpy, w) || ggml_metal_fusion_overlap(cpy, dst) || (res && ggml_metal_fusion_overlap(cpy, res))) {
            return false;
        }
        // dst may only alias the element-wise inputs exactly. With one token any exact alias is safe. With 2..32 tokens
        // the encoder runs one thread per channel over the tokens in order (kernel_inkling2_conv_state_seq_f32), which
        // reads element (c, t) before writing it, so an alias is safe if it maps (c, t, s) to the same address
        const bool seq = n_t > 1 && n_t <= GGML_METAL_CONV_STATE_SEQ_MAX;
        const size_t fs = sizeof(float);
        const ggml_tensor * ew[] = { r, cur, res };
        for (const ggml_tensor * t : ew) {
            if (!t || !ggml_metal_fusion_overlap(dst, t)) {
                continue;
            }
            if (t->data != dst->data || (n_t > 1 && !seq)) {
                return false;
            }
            if (n_t > 1 && t == cur && (cur->nb[1] != fs || cur->nb[0] != fs*n_c || (n_s > 1 && cur->nb[2] != fs*n_c*n_t))) {
                return false;
            }
        }
        if (ggml_metal_fusion_overlap(dst, past) || ggml_metal_fusion_overlap(dst, w)) {
            return false;
        }
    }
    return true;
}

static const std::vector<ggml_op> ops_conv_dyn = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV,
    GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_ADD, GGML_OP_SCALE
};

// Unsloth's convolve() (unslothai/llama.cpp mix): the inputs are made channel-major once, xt = cont(transpose(x)),
// and each lag window is a row-offset view of xt, so there is one CONT instead of one per lag
static const std::vector<ggml_op> ops_conv_dyn_xt = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV,
    GGML_OP_CONT,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_ADD, GGML_OP_SCALE
};

static const ggml_tensor * ggml_metal_fusion_unview(const ggml_tensor * t) {
    while (t && ggml_op_is_empty(t->op) && t->op != GGML_OP_NONE) {
        t = t->src[0];
    }
    return t;
}

// y = s0*(r + ((((conv + x[t+3]*tap0) + x[t+2]*tap1) + x[t+1]*tap2) + x[t]*tap3)) + s1, with the state store
static bool ggml_metal_fusion_check_conv_dyn(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_ink_fuse_off("dyn")) {
        return false;
    }
    // per-lag CONT layout (17 ops) or the shared-xt layout (14 ops)
    const bool xt_layout = fusion->ops.size() == ops_conv_dyn_xt.size();
    const int  n_ops     = (int) fusion->ops.size();
    const ggml_tensor * x    = nodes[0];
    const ggml_tensor * cpy  = nodes[1];
    const ggml_tensor * conv = nodes[2];
    const ggml_tensor * fin  = nodes[n_ops - 2];
    const ggml_tensor * scl  = nodes[n_ops - 1];
    if (conv->src[0] != x || scl->src[0] != fin || ggml_get_op_params_i32(x, 0) != 0) {
        return false;
    }
    const ggml_tensor * past = x->src[0];
    const ggml_tensor * cur  = x->src[1];
    const ggml_tensor * w    = conv->src[1];
    const int64_t d = w->ne[0], n_c = x->ne[1], n_s = x->ne[2], n_t = conv->ne[1];
    // prefill is faster unfused (the per-thread tap loop does not pay off there)
    if (n_t > 16) {
        return false;
    }
    if (d != 4 || n_s != 1 || x->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) ||
        x->ne[0] != d - 1 + n_t || cur->ne[0] != n_t || ggml_nelements(cpy) != (d - 1)*n_c || cpy->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * prev = conv;
    const ggml_tensor * tap0 = nullptr;
    int64_t n_h = 0;
    // shared-xt layout: xt = cont(transpose(x)), [n_c, d - 1 + n_t, n_s]
    const ggml_tensor * xt = xt_layout ? nodes[3] : nullptr;
    if (xt_layout) {
        const ggml_tensor * tr = xt->src[0];
        if (!tr || tr->op != GGML_OP_TRANSPOSE || tr->src[0] != x || xt->type != GGML_TYPE_F32 ||
            xt->ne[0] != n_c || xt->ne[1] != x->ne[0] || !ggml_is_contiguous(xt)) {
            return false;
        }
    }
    for (int l = 0; l < 4; ++l) {
        const ggml_tensor * mul = nodes[xt_layout ? 4 + 2*l : 4 + 3*l];
        const ggml_tensor * add = nodes[xt_layout ? 5 + 2*l : 5 + 3*l];
        if (xt_layout) {
            // window = view(xt) starting at row d - 1 - l: x[t + d - 1 - l, c] for token t, as in the per-lag layout
            const ggml_tensor * win = mul->src[0];
            if (!win || win->op != GGML_OP_VIEW || win->view_src != xt || win->view_offs != (size_t) (d - 1 - l)*xt->nb[1] ||
                win->nb[2] != xt->nb[1] || ggml_metal_fusion_unview(add->src[0]) != prev || ggml_metal_fusion_unview(add->src[1]) != mul) {
                return false;
            }
        } else {
            const ggml_tensor * ct = nodes[3 + 3*l];
            // ct = cont(transpose(view(x, offset (d - 1 - l) floats)))
            const ggml_tensor * tr = ct->src[0];
            if (!tr || tr->op != GGML_OP_TRANSPOSE || !tr->src[0] || tr->src[0]->op != GGML_OP_VIEW || tr->src[0]->src[0] != x ||
                tr->src[0]->view_offs != (size_t) (d - 1 - l)*sizeof(float)) {
                return false;
            }
            if (ggml_metal_fusion_unview(mul->src[0]) != ct || ggml_metal_fusion_unview(add->src[0]) != prev ||
                ggml_metal_fusion_unview(add->src[1]) != mul) {
                return false;
            }
        }
        const ggml_tensor * tap = mul->src[1];
        if (tap->op != GGML_OP_VIEW || tap->ne[0] != 1 || tap->type != GGML_TYPE_F32) {
            return false;
        }
        if (l == 0) {
            tap0 = tap; n_h = tap->ne[1];
            if (n_h <= 0 || n_c % n_h != 0 || tap->ne[2] != n_t) {
                return false;
            }
        } else if (tap->view_src != tap0->view_src || tap->view_offs != tap0->view_offs + l*sizeof(float) ||
                   tap->nb[1] != tap0->nb[1] || tap->nb[2] != tap0->nb[2]) {
            return false;
        }
        prev = add;
    }
    if (fin->src[1] != prev) {
        return false;
    }
    const ggml_tensor * r = fin->src[0];
    if (r->type != GGML_TYPE_F32 || !ggml_is_contiguous(r) || ggml_nelements(r) != n_c*n_t || !ggml_is_contiguous(scl)) {
        return false;
    }
    int outputs[2] = { node_idxs[idx + 1], node_idxs[idx + n_ops - 1] };
    if (!ggml_metal_fusion_can_fuse_raw(gf, node_idxs[idx], node_idxs[idx + n_ops - 1], outputs, 2)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        for (const ggml_tensor * t : { past, cur, w, r, (const ggml_tensor *) tap0, scl }) {
            if (ggml_metal_fusion_overlap(cpy, t)) return false;
        }
        for (const ggml_tensor * t : { r, cur }) {
            if (ggml_metal_fusion_overlap(scl, t) && (n_t > 1 || t->data != scl->data)) return false;
        }
        if (ggml_metal_fusion_overlap(scl, past) || ggml_metal_fusion_overlap(scl, w) || ggml_metal_fusion_overlap(scl, tap0)) {
            return false;
        }
    }
    return true;
}

static const std::vector<ggml_op> ops_mix_cat = {
    GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_CONT, GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT
};
static const std::vector<ggml_op> ops_mix_one = {
    GGML_OP_RMS_NORM, GGML_OP_CONT, GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT
};

// states = [prefix..., rms_norm(cur)], y_q = sum_l softmax_l(scale*<state_l, q>)*state_l
static bool ggml_metal_fusion_check_mix(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_ink_fuse_off("mix")) {
        return false;
    }
    const bool cat = fusion->ops.size() == 7;
    const ggml_tensor * rms = nodes[0];
    const ggml_tensor * st  = cat ? nodes[1] : rms;
    const int o = cat ? 1 : 0;
    const ggml_tensor * ct  = nodes[1 + o];
    const ggml_tensor * rp  = nodes[2 + o];
    const ggml_tensor * mm1 = nodes[3 + o];
    const ggml_tensor * sm  = nodes[4 + o];
    const ggml_tensor * mm2 = nodes[5 + o];
    if (cat && (st->src[1] != rms || ggml_get_op_params_i32(st, 0) != 1)) {
        return false;
    }
    if (!ct->src[0] || ct->src[0]->op != GGML_OP_TRANSPOSE || ct->src[0]->src[0] != st ||
        mm1->src[0] != st || mm1->src[1] != rp || sm->src[0] != mm1 || sm->src[1] != nullptr || sm->src[2] != nullptr ||
        mm2->src[0] != ct || mm2->src[1] != sm) {
        return false;
    }
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) sm->op_params + 1, sizeof(float));
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * q = rp->src[0];
    const int64_t n = x->ne[0], L = st->ne[1], nq = q->ne[1], T = st->ne[2];
    if (max_bias != 0.0f || n != 2304 || x->ne[1] != 1 || x->nb[0] != sizeof(float) || x->type != GGML_TYPE_F32 ||
        q->type != GGML_TYPE_F32 || !ggml_is_contiguous(q) || q->ne[0] != n || nq > 4 || L > 16 ||
        st->type != GGML_TYPE_F32 || mm2->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm2) ||
        mm2->ne[0] != n || mm2->ne[1] != nq || mm2->ne[2] != T || x->ne[2] != T) {
        return false;
    }
    if (cat) {
        const ggml_tensor * p = st->src[0];
        if (p->type != GGML_TYPE_F32 || p->nb[0] != sizeof(float) || p->ne[0] != n || p->ne[1] != L - 1 || p->ne[2] != T ||
            p->nb[1] % 16 != 0 || p->nb[2] % 16 != 0) {
            return false;
        }
    }
    if (x->nb[2] % 16 != 0) {
        return false;
    }
    int outputs[1] = { node_idxs[idx + (int) fusion->ops.size() - 1] };
    if (!ggml_metal_fusion_can_fuse_raw(gf, node_idxs[idx], outputs[0], outputs, 1)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(mm2, x) || ggml_metal_fusion_overlap(mm2, q) || (cat && ggml_metal_fusion_overlap(mm2, st->src[0]))) {
            return false;
        }
    }
    return true;
}

// Unsloth's mix() (unslothai/llama.cpp mix): the stack and its transpose are concatenated directly (no CONT), and one
// token broadcasts the queries as is (no REPEAT). The graph emits the transposed concat first:
//   RMS_NORM, CONCAT(stack_t, rms_t, 0), CONCAT(stack, rms, 1), MUL_MAT(states, q), SOFT_MAX, MUL_MAT(states_t, scores)
// and, with no earlier blocks, RMS_NORM, MUL_MAT, SOFT_MAX, MUL_MAT.
// The fused kernel reads the stack (not its transpose) and x, and normalizes x itself: the same y as the chain.
static const std::vector<ggml_op> ops_mix_xt_cat = {
    GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_CONCAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT
};
static const std::vector<ggml_op> ops_mix_xt_one = {
    GGML_OP_RMS_NORM, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT
};
// with 2+ tokens (speculative verify) mix() repeats the queries over the tokens; DFS emits the REPEAT after the stacks
static const std::vector<ggml_op> ops_mix_xt_cat_rep = {
    GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_CONCAT, GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT
};
static const std::vector<ggml_op> ops_mix_xt_one_rep = {
    GGML_OP_RMS_NORM, GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT
};

static bool ggml_metal_fusion_check_mix_xt(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_ink_fuse_off("mix")) {
        return false;
    }
    const bool cat = nodes[1]->op == GGML_OP_CONCAT;
    const bool rep = fusion->ops[cat ? 3 : 1] == GGML_OP_REPEAT;
    const int  o   = (cat ? 2 : 0) + (rep ? 1 : 0);
    const ggml_tensor * rms = nodes[0];
    const ggml_tensor * stt = cat ? nodes[1] : nullptr;  // transposed states [L, n, T]
    const ggml_tensor * st  = cat ? nodes[2] : nullptr;  // states [n, L, T]
    const ggml_tensor * mm1 = nodes[1 + o];
    const ggml_tensor * sm  = nodes[2 + o];
    const ggml_tensor * mm2 = nodes[3 + o];

    const ggml_tensor * x = rms->src[0];
    // the kernel broadcasts the queries over the tokens: with REPEAT, read its source
    const ggml_tensor * qr = rep ? nodes[o] : nullptr;
    if (rep && (mm1->src[1] != qr || !qr->src[0] || qr->ne[2] != x->ne[2] || qr->ne[1] != qr->src[0]->ne[1] ||
                qr->ne[0] != qr->src[0]->ne[0] || qr->ne[3] != 1)) {
        return false;
    }
    const ggml_tensor * q = rep ? qr->src[0] : mm1->src[1];
    if (!x || !q) {
        return false;
    }
    const int64_t n = x->ne[0], T = x->ne[2], nq = q->ne[1];

    // the states and their transpose: with a prefix, the two concats over it; without, rms itself and a reshape of it
    const ggml_tensor * states   = cat ? st : rms;
    const ggml_tensor * states_t = mm2->src[0];
    if (cat) {
        if (st->src[1] != rms || ggml_get_op_params_i32(st, 0) != 1 || stt != states_t || ggml_get_op_params_i32(stt, 0) != 0 ||
            ggml_metal_fusion_unview(stt->src[1]) != rms) {
            return false;
        }
    } else if (ggml_metal_fusion_unview(states_t) != rms) {
        return false;
    }
    const int64_t L = states->ne[1];
    if (mm1->src[0] != states || sm->src[0] != mm1 || sm->src[1] != nullptr || sm->src[2] != nullptr || mm2->src[1] != sm ||
        states_t->ne[0] != L || states_t->ne[1] != n || states_t->ne[2] != T) {
        return false;
    }
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) sm->op_params + 1, sizeof(float));
    // the kernel is written for n = 2304 (576 float4 threads), at most 4 queries and 16 states
    if (max_bias != 0.0f || n != 2304 || x->ne[1] != 1 || x->nb[0] != sizeof(float) || x->type != GGML_TYPE_F32 ||
        q->type != GGML_TYPE_F32 || !ggml_is_contiguous(q) || q->ne[0] != n || q->ne[2] != 1 || nq > 4 || L > 16 ||
        states->type != GGML_TYPE_F32 || mm2->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm2) ||
        mm2->ne[0] != n || mm2->ne[1] != nq || mm2->ne[2] != T) {
        return false;
    }
    if (cat) {
        const ggml_tensor * p = st->src[0];
        if (p->type != GGML_TYPE_F32 || p->nb[0] != sizeof(float) || p->ne[0] != n || p->ne[1] != L - 1 || p->ne[2] != T ||
            p->nb[1] % 16 != 0 || p->nb[2] % 16 != 0) {
            return false;
        }
    }
    if (x->nb[2] % 16 != 0) {
        return false;
    }
    // only y leaves the chain: rms, the states and their transpose must have no other consumer
    int outputs[1] = { node_idxs[idx + (int) fusion->ops.size() - 1] };
    if (!ggml_metal_fusion_can_fuse_raw(gf, node_idxs[idx], outputs[0], outputs, 1)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(mm2, x) || ggml_metal_fusion_overlap(mm2, q) || (cat && ggml_metal_fusion_overlap(mm2, st->src[0]))) {
            return false;
        }
    }
    return true;
}

static const std::vector<ggml_op> ops_ctrl_tail = {
    GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD
};

// out = (c - tanh(f)*c) + tanh(g)*m
static bool ggml_metal_fusion_check_ctrl_tail(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_ink_fuse_off("ctrl")) {
        return false;
    }
    const ggml_tensor * tf  = nodes[0];
    const ggml_tensor * mf  = nodes[1];
    const ggml_tensor * sub = nodes[2];
    const ggml_tensor * tg  = nodes[3];
    const ggml_tensor * mg  = nodes[4];
    const ggml_tensor * out = nodes[5];
    if (ggml_get_unary_op(tf) != GGML_UNARY_OP_TANH || ggml_get_unary_op(tg) != GGML_UNARY_OP_TANH) {
        return false;
    }
    if (mf->src[0] != tf || sub->src[1] != mf || mf->src[1] != sub->src[0] || mg->src[0] != tg ||
        out->src[0] != sub || out->src[1] != mg) {
        return false;
    }
    const ggml_tensor * c = sub->src[0];
    const ggml_tensor * f = tf->src[0];
    const ggml_tensor * g = tg->src[0];
    const ggml_tensor * m = mg->src[1];
    const ggml_tensor * ts[] = { c, f, g, m, out };
    for (const ggml_tensor * t : ts) {
        if (t->type != GGML_TYPE_F32 || !ggml_are_same_shape(t, out) || t->nb[0] != sizeof(float) || t->ne[2] != 1 || t->ne[3] != 1) {
            return false;
        }
    }
    if (!ggml_is_contiguous(out)) {
        return false;
    }
    int outputs[1] = { node_idxs[idx + 5] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 6, fusion->ops.data(), outputs, 1)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        for (const ggml_tensor * t : { c, f, g, m }) {
            if (ggml_metal_fusion_overlap(out, t) && (t->data != out->data || !ggml_are_same_layout(t, out))) {
                return false;
            }
        }
    }
    return true;
}

static const std::vector<ggml_op> ops_situ = {
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL
};

// out = (s1*tanh(s0*g + b0) + b1)*sigmoid(g) * (s3*tanh(s2*u + b2) + b3)
static bool ggml_metal_fusion_check_situ(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_ink_fuse_off("situ")) {
        return false;
    }
    const ggml_tensor * sg0 = nodes[0], * tg = nodes[1], * sg1 = nodes[2], * sig = nodes[3], * act = nodes[4];
    const ggml_tensor * su0 = nodes[5], * tu = nodes[6], * su1 = nodes[7], * out = nodes[8];
    if (ggml_get_unary_op(tg) != GGML_UNARY_OP_TANH || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(tu) != GGML_UNARY_OP_TANH) {
        return false;
    }
    const ggml_tensor * g = sg0->src[0];
    const ggml_tensor * u = su0->src[0];
    if (tg->src[0] != sg0 || sg1->src[0] != tg || sig->src[0] != g || act->src[0] != sg1 || act->src[1] != sig ||
        tu->src[0] != su0 || su1->src[0] != tu || out->src[0] != act || out->src[1] != su1) {
        return false;
    }
    for (const ggml_tensor * t : { g, u, out }) {
        if (t->type != GGML_TYPE_F32 || !ggml_are_same_shape(t, out) || t->nb[0] != sizeof(float) || t->ne[3] != 1) {
            return false;
        }
    }
    if (!ggml_is_contiguous(out)) {
        return false;
    }
    int outputs[1] = { node_idxs[idx + 8] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 9, fusion->ops.data(), outputs, 1)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL && (ggml_metal_fusion_overlap(out, g) || ggml_metal_fusion_overlap(out, u))) {
        return false;
    }
    return true;
}

static const std::vector<ggml_op> ops_relbias = {
    GGML_OP_SUB, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_CPY
};
// the same with the F16 -> F32 cast of the input mask inside the chain
static const std::vector<ggml_op> ops_relbias_cast = {
    GGML_OP_SUB, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_CPY, GGML_OP_ADD, GGML_OP_CPY
};

// Unsloth's dense decode path (unslothai/llama.cpp mix): the bias is cast to F16 by a CPY into the mask layout and the
// mask is added in F16: SUB CONT GET_ROWS CPY ADD, dst = cast(table - sink) + mask
static const std::vector<ggml_op> ops_relbias_pre = {
    GGML_OP_SUB, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_CPY, GGML_OP_ADD
};

static bool ggml_metal_fusion_check_relbias_pre(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_ink_fuse_off("relbias")) {
        return false;
    }
    GGML_UNUSED(fusion);
    const ggml_tensor * sub = nodes[0], * c0 = nodes[1], * gr = nodes[2], * cpy = nodes[3], * add = nodes[4];
    const ggml_tensor * tbl = sub->src[0];
    const ggml_tensor * snk = sub->src[1];
    const ggml_tensor * p0  = c0->src[0];
    if (!p0 || p0->op != GGML_OP_PERMUTE || p0->src[0] != sub || gr->src[0] != c0) {
        return false;
    }
    // cpy(permute(reshape(gr), 2, 0, 1, 3) -> F16 tensor), then add(cpy, mask)
    const ggml_tensor * p1 = cpy->src[0];
    if (!p1 || p1->op != GGML_OP_PERMUTE || !p1->src[0] || p1->src[0]->op != GGML_OP_RESHAPE || p1->src[0]->src[0] != gr) {
        return false;
    }
    const int32_t * a0 = (const int32_t *) p0->op_params;
    const int32_t * a1 = (const int32_t *) p1->op_params;
    if (a0[0] != 1 || a0[1] != 0 || a0[2] != 2 || a0[3] != 3 || a1[0] != 2 || a1[1] != 0 || a1[2] != 1 || a1[3] != 3) {
        return false;
    }
    if (ggml_metal_fusion_unview(add->src[0]) != cpy && add->src[0] != cpy) {
        return false;
    }
    const ggml_tensor * rel  = gr->src[1];
    const ggml_tensor * mask = add->src[1];
    const int64_t H = tbl->ne[1], T = tbl->ne[2];
    if (tbl->type != GGML_TYPE_F32 || snk->type != GGML_TYPE_F32 || rel->type != GGML_TYPE_I32 ||
        cpy->type != GGML_TYPE_F16 || add->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16 ||
        tbl->ne[3] != 1 || tbl->nb[0] != sizeof(float) || snk->ne[0] != 1 || snk->ne[1] != H || snk->ne[2] != T ||
        rel->ne[1] != T || rel->ne[2] != 1 || rel->nb[0] != sizeof(int32_t) ||
        add->ne[2] != H || add->ne[0] != rel->ne[0] || add->ne[1]*add->ne[3] != T || !ggml_are_same_shape(cpy, add) ||
        mask->ne[0] != add->ne[0] || mask->ne[1] != add->ne[1] || mask->ne[3] != add->ne[3] || (mask->ne[2] != 1 && mask->ne[2] != H) ||
        !ggml_is_contiguous(add)) {
        return false;
    }
    // the CPY writes into a tensor made outside the chain (a view of it), so it is listed as an output to pass the
    // view check; the fused kernel does not write it, so the ADD must be its only consumer
    // (the CPY node is a view of its destination and can list itself as a source: that is not a consumer)
    int self_uses = 0;
    for (int k = 0; k < GGML_MAX_SRC; ++k) {
        self_uses += cpy->src[k] == cpy;
    }
    if (ggml_node_get_use_count(gf, node_idxs[idx + 3]) - self_uses != 1) {
        return false;
    }
    int outputs[2] = { node_idxs[idx + 3], node_idxs[idx + 4] };
    if (!ggml_metal_fusion_can_fuse_raw(gf, node_idxs[idx], outputs[1], outputs, 2)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        for (const ggml_tensor * t : { tbl, snk, rel, mask }) {
            if (ggml_metal_fusion_overlap(add, t)) {
                return false;
            }
        }
    }
    return true;
}

// dst[kv, tt, h, s] = cast((table[rel[kv, t], h, t] - sink[h, t]) + mask[kv, tt, ., s]), t = tt + s*(T/S)
static bool ggml_metal_fusion_check_relbias_impl(
              bool                      cast,
              int                       n_ops,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_ink_fuse_off("relbias")) {
        return false;
    }
    const ggml_tensor * sub = nodes[0], * c0 = nodes[1], * gr = nodes[2], * c1 = nodes[3];
    const ggml_tensor * add = nodes[cast ? 5 : 4], * cpy = nodes[cast ? 6 : 5];
    const ggml_tensor * tbl = sub->src[0];
    const ggml_tensor * snk = sub->src[1];
    // c0 = cont(permute(sub, 1, 0, 2, 3)), gr = get_rows(c0, rel), c1 = cont(permute(reshape(gr), 2, 0, 1, 3))
    const ggml_tensor * p0 = c0->src[0];
    if (!p0 || p0->op != GGML_OP_PERMUTE || p0->src[0] != sub || gr->src[0] != c0) {
        return false;
    }
    const ggml_tensor * p1 = c1->src[0];
    if (!p1 || p1->op != GGML_OP_PERMUTE || !p1->src[0] || p1->src[0]->op != GGML_OP_RESHAPE || p1->src[0]->src[0] != gr) {
        return false;
    }
    const int32_t * a0 = (const int32_t *) p0->op_params;
    const int32_t * a1 = (const int32_t *) p1->op_params;
    if (a0[0] != 1 || a0[1] != 0 || a0[2] != 2 || a0[3] != 3 || a1[0] != 2 || a1[1] != 0 || a1[2] != 1 || a1[3] != 3) {
        return false;
    }
    if (add->src[0] != c1 || cpy->src[0] != add) {
        return false;
    }
    const ggml_tensor * rel  = gr->src[1];
    const ggml_tensor * mask = add->src[1];
    if (cast) {
        if (mask != nodes[4] || mask->type != GGML_TYPE_F32 || mask->src[0]->type != GGML_TYPE_F16 ||
            !ggml_are_same_shape(mask, mask->src[0])) {
            return false;
        }
        mask = mask->src[0];
    }
    const int64_t D = tbl->ne[0], H = tbl->ne[1], T = tbl->ne[2];
    if (tbl->type != GGML_TYPE_F32 || snk->type != GGML_TYPE_F32 || mask->type != (cast ? GGML_TYPE_F16 : GGML_TYPE_F32) ||
        rel->type != GGML_TYPE_I32 ||
        tbl->ne[3] != 1 || tbl->nb[0] != sizeof(float) || snk->ne[0] != 1 || snk->ne[1] != H || snk->ne[2] != T ||
        rel->ne[1] != T || rel->ne[2] != 1 || rel->nb[0] != sizeof(int32_t) ||
        add->ne[2] != H || add->ne[0] != rel->ne[0] || add->ne[1]*add->ne[3] != T ||
        mask->ne[0] != add->ne[0] || mask->ne[1] != add->ne[1] || mask->ne[3] != add->ne[3] || (mask->ne[2] != 1 && mask->ne[2] != H) ||
        (cpy->type != GGML_TYPE_F16 && cpy->type != GGML_TYPE_F32) || !ggml_are_same_shape(cpy, add) || !ggml_is_contiguous(cpy)) {
        return false;
    }
    GGML_UNUSED(D);
    // the permute/reshape views of the intermediates are part of the chain: check the raw node range
    int outputs[1] = { node_idxs[idx + n_ops - 1] };
    if (!ggml_metal_fusion_can_fuse_raw(gf, node_idxs[idx], outputs[0], outputs, 1)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        for (const ggml_tensor * t : { tbl, snk, rel, mask }) {
            if (ggml_metal_fusion_overlap(cpy, t)) {
                return false;
            }
        }
    }
    return true;
}

static bool ggml_metal_fusion_check_relbias(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    return ggml_metal_fusion_check_relbias_impl(fusion->ops.size() == 7, (int) fusion->ops.size(), nodes, gf, node_idxs, idx, mode);
}

// INK-14 item 2: one token (decode) only: the rel-bias table product tbl = mul_mat(w, r), w [K, D] (the padded table,
// K = 16), r [K, H], folded into the relbias kernel: each element computes its own entry tbl[h][d] as the mat-vec does
// (kernel_mul_mv_f32_f32_short_t: 0, then += w[d][i]*r[h][i] in order of i), so the result is bit-identical and the
// table product's dispatch and its dependent barrier go. GGML_METAL_NO_INK_FUSE=relbiasmm (or relbias) turns it off.
static bool ggml_metal_fusion_check_relbias_pre(const ggml_metal_fusion *, const ggml_tensor * const *, const ggml_cgraph *,
        const int *, int, ggml_metal_fusion_mode);

static const std::vector<ggml_op> ops_relbias_mm_pre = {
    GGML_OP_MUL_MAT, GGML_OP_SUB, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_CPY, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_relbias_mm = {
    GGML_OP_MUL_MAT, GGML_OP_SUB, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_CPY
};
static const std::vector<ggml_op> ops_relbias_mm_cast = {
    GGML_OP_MUL_MAT, GGML_OP_SUB, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_CPY, GGML_OP_ADD, GGML_OP_CPY
};

static bool ggml_metal_fusion_check_relbias_mm_impl(
        const ggml_metal_fusion       * fusion,
              int                       n_ops,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_ink_fuse_off("relbiasmm")) {
        return false;
    }
    const ggml_tensor * mm = nodes[0], * sub = nodes[1];
    static const bool dbg = getenv("GGML_METAL_INK14_DBG") != nullptr;
    if (dbg) {
        fprintf(stderr, "ink14 relbias_mm try n_ops %d mode %d: mm %s [%lld,%lld,%lld] w %s %s [%lld,%lld] r %s [%lld,%lld,%lld] sub.src0==mm %d\n", n_ops, (int) mode,
            mm->name, (long long) mm->ne[0], (long long) mm->ne[1], (long long) mm->ne[2], ggml_op_name(mm->src[0]->op), ggml_type_name(mm->src[0]->type),
            (long long) mm->src[0]->ne[0], (long long) mm->src[0]->ne[1], ggml_type_name(mm->src[1]->type),
            (long long) mm->src[1]->ne[0], (long long) mm->src[1]->ne[1], (long long) mm->src[1]->ne[2], sub->src[0] == mm);
    }
    const ggml_tensor * w  = mm->src[0], * r = mm->src[1];
    if (sub->src[0] != mm || mm->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = w->ne[0];
    if (K < 1 || K > 32 || r->ne[0] != K || w->nb[0] != sizeof(float) || r->nb[0] != sizeof(float) ||
        w->ne[2] != 1 || w->ne[3] != 1 || r->ne[2] != 1 || r->ne[3] != 1 ||
        mm->ne[0] != w->ne[1] || mm->ne[1] != r->ne[1] || mm->ne[2] != 1 || mm->ne[3] != 1) {
        return false;
    }
    // 6 ops: the Unsloth chain (ops_relbias_pre, dst = the ADD, the CPY a listed output); 7 / 8: ops_relbias(_cast)
    const bool pre = n_ops == 6;
    if (pre ? !ggml_metal_fusion_check_relbias_pre(fusion, nodes + 1, gf, node_idxs, idx + 1, mode)
            : !ggml_metal_fusion_check_relbias_impl(n_ops == 8, n_ops - 1, nodes + 1, gf, node_idxs, idx + 1, mode)) {
        if (dbg) fprintf(stderr, "ink14 relbias_mm: inner check failed (pre %d)\n", pre);
        return false;
    }
    // the table product's output is read by the SUB only
    int outputs[2] = { node_idxs[idx + n_ops - (pre ? 2 : 1)], node_idxs[idx + n_ops - 1] };
    if (!ggml_metal_fusion_can_fuse_raw(gf, node_idxs[idx], node_idxs[idx + n_ops - 1], pre ? outputs : outputs + 1, pre ? 2 : 1)) {
        if (dbg) fprintf(stderr, "ink14 relbias_mm: raw check failed\n");
        return false;
    }
    if (dbg) fprintf(stderr, "ink14 relbias_mm: OK\n");
    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_tensor * cpy = nodes[n_ops - 1];
        if (ggml_metal_fusion_overlap(cpy, w) || ggml_metal_fusion_overlap(cpy, r)) {
            return false;
        }
    }
    return true;
}

static bool ggml_metal_fusion_check_relbias_mm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    return ggml_metal_fusion_check_relbias_mm_impl(fusion, (int) fusion->ops.size(), nodes, gf, node_idxs, idx, mode);
}

// INK-14: the same with the PAD of the table weight in front (w = pad(w0, 0, 1): one zero row): the per-token PAD of a
// constant goes too. The kernel reads w0 and takes row D (= w0->ne[1]) as zero: the mat-vec of the zero row sums
// 0 + 0*y[i], which is +0, so b is +0 either way. GGML_METAL_NO_INK_FUSE=relbiaspad turns this one off.
static const std::vector<ggml_op> ops_relbias_pmm = {
    GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_CPY
};
static const std::vector<ggml_op> ops_relbias_pmm_cast = {
    GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_CPY, GGML_OP_ADD, GGML_OP_CPY
};
static const std::vector<ggml_op> ops_relbias_pmm_pre = {
    GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_CPY, GGML_OP_ADD
};

static bool ggml_metal_fusion_check_relbias_pmm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_ink_fuse_off("relbiaspad")) {
        return false;
    }
    const int n_ops = (int) fusion->ops.size();
    const ggml_tensor * pad = nodes[0], * mm = nodes[1];
    const ggml_tensor * w0  = pad->src[0];
    const int32_t * pp = (const int32_t *) pad->op_params;
    if (mm->src[0] != pad || w0->type != GGML_TYPE_F32 || pad->type != GGML_TYPE_F32 || !ggml_is_contiguous(w0) ||
        pp[0] != 0 || pp[1] != 0 || pp[2] != 0 || pp[3] != 1 || pp[4] != 0 || pp[5] != 0 || pp[6] != 0 || pp[7] != 0 || pp[8] != 0 ||
        pad->ne[0] != w0->ne[0] || pad->ne[1] != w0->ne[1] + 1 || w0->ne[2] != 1 || w0->ne[3] != 1) {
        return false;
    }
    if (ggml_node_get_use_count(gf, node_idxs[idx]) != 1) {
        return false;
    }
    if (!ggml_metal_fusion_check_relbias_mm_impl(fusion, n_ops - 1, nodes + 1, gf, node_idxs, idx + 1, mode)) {
        return false;
    }
    const bool pre = n_ops == 7;
    int outputs[2] = { node_idxs[idx + n_ops - (pre ? 2 : 1)], node_idxs[idx + n_ops - 1] };
    if (!ggml_metal_fusion_can_fuse_raw(gf, node_idxs[idx], node_idxs[idx + n_ops - 1], pre ? outputs : outputs + 1, pre ? 2 : 1)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL && ggml_metal_fusion_overlap(nodes[n_ops - 1], w0)) {
        return false;
    }
    return true;
}

static const std::vector<ggml_op> ops_l2_clip = {
    GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT, GGML_OP_SCALE, GGML_OP_FILL, GGML_OP_DIV, GGML_OP_CLAMP, GGML_OP_MUL
};
static const std::vector<ggml_op> ops_l2_clip_scaled = {
    GGML_OP_MUL, GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT, GGML_OP_SCALE, GGML_OP_FILL, GGML_OP_DIV, GGML_OP_CLAMP, GGML_OP_MUL
};
// the threshold filled once per graph outside the chain (Unsloth's clip(): clip_limits): DIV(fill, norm) with the FILL
// computed earlier, so the chain itself has no FILL
static const std::vector<ggml_op> ops_l2_clip_hoisted = {
    GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_CLAMP, GGML_OP_MUL
};
static const std::vector<ggml_op> ops_l2_clip_hoisted_scaled = {
    GGML_OP_MUL, GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_CLAMP, GGML_OP_MUL
};

// y = x [* s]; out = y * clamp(thr / (sqrt(sum_rows(y^2)) + eps), 0, 1)
static bool ggml_metal_fusion_check_l2_clip(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_ink_fuse_off("clip")) {
        return false;
    }
    GGML_UNUSED(mode);
    // leading MUL (scaled) or not; FILL inside the chain or hoisted out of it (the threshold tensor of an earlier FILL)
    const int  o       = fusion->ops[0] == GGML_OP_MUL ? 1 : 0;
    const bool hoisted = (int) fusion->ops.size() == 7 + o;
    const int  h       = hoisted ? 1 : 0;
    const ggml_tensor * y    = o ? nodes[0] : nodes[0]->src[0];
    const ggml_tensor * sqr  = nodes[o + 0];
    const ggml_tensor * sum  = nodes[o + 1];
    const ggml_tensor * sqt  = nodes[o + 2];
    const ggml_tensor * scl  = nodes[o + 3];
    const ggml_tensor * div  = nodes[o + 5 - h];
    const ggml_tensor * fil  = hoisted ? div->src[0] : nodes[o + 4];
    const ggml_tensor * clp  = nodes[o + 6 - h];
    const ggml_tensor * out  = nodes[o + 7 - h];

    if (!fil || fil->op != GGML_OP_FILL || fil->type != GGML_TYPE_F32 || !ggml_are_same_shape(fil, scl)) {
        return false;
    }
    if (sqr->src[0] != y || sum->src[0] != sqr || sqt->src[0] != sum || scl->src[0] != sqt ||
        (!hoisted && fil->src[0] != scl) || div->src[0] != fil || div->src[1] != scl || clp->src[0] != div) {
        return false;
    }
    if (!((out->src[0] == y && out->src[1] == clp) || (out->src[1] == y && out->src[0] == clp))) {
        return false;
    }
    const ggml_tensor * x = y;
    const ggml_tensor * s = nullptr;
    if (o) {
        const ggml_tensor * m = nodes[0];
        x = ggml_are_same_shape(m, m->src[0]) ? m->src[0] : m->src[1];
        s = (x == m->src[0]) ? m->src[1] : m->src[0];
        if (!ggml_are_same_shape(m, x) || s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) ||
            s->ne[0] != x->ne[0] || (s->ne[1] != 1 && s->ne[1] != x->ne[1]) || s->ne[2] != 1 || s->ne[3] != 1) {
            return false;
        }
    }
    if (x->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(x) || !ggml_is_contiguous(out) ||
        !ggml_are_same_shape(out, x) || x->ne[0] % 4 != 0 || x->ne[0] > 128 || x->nb[1] % 16 != 0) {
        return false;
    }
    // the scale node must only add a bias
    if (ggml_get_op_params_f32(scl, 0) != 1.0f) {
        return false;
    }
    int outputs[1] = { node_idxs[idx + (int) fusion->ops.size() - 1] };
    return ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, (int) fusion->ops.size(), fusion->ops.data(), outputs, 1);
}

static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {
    { GGML_METAL_FUSION_NORM_MUL,     ops_norm_mul,         {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_norm_mul_add,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_norm_scale,       {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL,     ops_rms_norm_mul,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_rms_norm_mul_add, {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_rms_norm_scale,   {}, false, ggml_metal_fusion_check_norm },

    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_2, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_3, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_4, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_5, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_6, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_7, {}, false, ggml_metal_fusion_check_add_chain },

    { GGML_METAL_FUSION_SNAKE, ops_snake, {}, false, ggml_metal_fusion_check_snake },

    { GGML_METAL_FUSION_GDN_CACHE, ops_gdn_cache, {}, true, ggml_metal_fusion_check_gdn_cache },

    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe,                     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_scale,               {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm,                {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale,          {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_bias,           {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_bias,     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp,                  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_scale,            {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm,             {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale,       {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_bias,        {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale_bias,  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig,                 {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_scale,           {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm,            {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale,      {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_bias,       {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale_bias, {2}, true, ggml_metal_fusion_check_topk_moe },

    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_2, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_3, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_4, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_5, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_6, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_7, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_8, {}, true, ggml_metal_fusion_check_moe_reduce },

    { GGML_METAL_FUSION_SSM_CONV_SILU, ops_ssm_conv_silu, {}, false, ggml_metal_fusion_check_ssm_conv_silu },

    { GGML_METAL_FUSION_MUL_MAT_ADD, ops_mul_mat_add, {}, false, ggml_metal_fusion_check_mul_mat_add },

    { GGML_METAL_FUSION_EXP_SCALE, ops_exp_scale, {}, true, ggml_metal_fusion_check_exp_scale },

    { GGML_METAL_FUSION_L2_CLIP, ops_l2_clip,        {}, true, ggml_metal_fusion_check_l2_clip },

    { GGML_METAL_FUSION_CONV_STATE, ops_conv_state,     {}, true, ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CONV_STATE, ops_conv_state_res, {}, true, ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_CTRL_TAIL,  ops_ctrl_tail,      {}, true, ggml_metal_fusion_check_ctrl_tail },
    { GGML_METAL_FUSION_SITU,       ops_situ,           {}, true, ggml_metal_fusion_check_situ },
    { GGML_METAL_FUSION_RELBIAS,    ops_relbias_pmm,      {}, true, ggml_metal_fusion_check_relbias_pmm },
    { GGML_METAL_FUSION_RELBIAS,    ops_relbias_pmm_cast, {}, true, ggml_metal_fusion_check_relbias_pmm },
    { GGML_METAL_FUSION_RELBIAS,    ops_relbias_pmm_pre,  {}, true, ggml_metal_fusion_check_relbias_pmm },
    { GGML_METAL_FUSION_RELBIAS,    ops_relbias_mm,      {}, true, ggml_metal_fusion_check_relbias_mm },
    { GGML_METAL_FUSION_RELBIAS,    ops_relbias_mm_cast, {}, true, ggml_metal_fusion_check_relbias_mm },
    { GGML_METAL_FUSION_RELBIAS,    ops_relbias_mm_pre,  {}, true, ggml_metal_fusion_check_relbias_mm },
    { GGML_METAL_FUSION_RELBIAS,    ops_relbias,        {}, true, ggml_metal_fusion_check_relbias },
    { GGML_METAL_FUSION_RELBIAS,    ops_relbias_cast,   {}, true, ggml_metal_fusion_check_relbias },
    { GGML_METAL_FUSION_RELBIAS,    ops_relbias_pre,    {}, true, ggml_metal_fusion_check_relbias_pre },
    { GGML_METAL_FUSION_CONV_DYN,   ops_conv_dyn,       {}, true, ggml_metal_fusion_check_conv_dyn },
    { GGML_METAL_FUSION_CONV_DYN,   ops_conv_dyn_xt,    {}, true, ggml_metal_fusion_check_conv_dyn },
    { GGML_METAL_FUSION_MIX,        ops_mix_cat,        {}, true, ggml_metal_fusion_check_mix },
    { GGML_METAL_FUSION_MIX,        ops_mix_one,        {}, true, ggml_metal_fusion_check_mix },
    { GGML_METAL_FUSION_MIX,        ops_mix_xt_cat,     {}, true, ggml_metal_fusion_check_mix_xt },
    { GGML_METAL_FUSION_MIX,        ops_mix_xt_one,     {}, true, ggml_metal_fusion_check_mix_xt },
    { GGML_METAL_FUSION_MIX,        ops_mix_xt_cat_rep, {}, true, ggml_metal_fusion_check_mix_xt },
    { GGML_METAL_FUSION_MIX,        ops_mix_xt_one_rep, {}, true, ggml_metal_fusion_check_mix_xt },
    { GGML_METAL_FUSION_L2_CLIP, ops_l2_clip_scaled, {}, true, ggml_metal_fusion_check_l2_clip },
    { GGML_METAL_FUSION_L2_CLIP, ops_l2_clip_hoisted,        {}, true, ggml_metal_fusion_check_l2_clip },
    { GGML_METAL_FUSION_L2_CLIP, ops_l2_clip_hoisted_scaled, {}, true, ggml_metal_fusion_check_l2_clip },
};

// ---- alloc deps -----------------------------------------------------------

static bool ggml_metal_fusion_match_raw_pattern(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops) {
    if (node_idx < 0 || node_idx + (int) ops.size() > gf->n_nodes) {
        return false;
    }

    for (int i = 0; i < (int) ops.size(); ++i) {
        if (gf->nodes[node_idx + i]->op != ops[i]) {
            return false;
        }
    }

    return true;
}

static void ggml_metal_fusion_add_pattern_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf,
        const ggml_metal_fusion * fusion,
        int node_idx) {
    const int last_node = node_idx + (int) fusion->ops_all.size() - 1;

    // keep all external inputs alive until the fused output
    std::set<ggml_tensor *> seen;
    for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
        ggml_tensor * node = gf->nodes[node_idx + j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src && seen.insert(src).second) {
                add_alloc_dep(user_data, src, gf->nodes[last_node]);
            }
        }
        seen.insert(node);
    }
}

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_metal_fusion * best = nullptr;
        int best_raw = 0;

        for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
            if ((int) fusion.ops_all.size() <= best_raw) {
                continue;
            }
            if (ggml_metal_fusion_match_raw_pattern(gf, i, fusion.ops_all)) {
                best = &fusion;
                best_raw = (int) fusion.ops_all.size();
            }
        }

        if (best) {
            ggml_metal_fusion_add_pattern_alloc_deps(user_data, add_alloc_dep, gf, best, i);
            i += best_raw - 1;
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string ggml_metal_fusion_label(const ggml_metal_fusion * fusion) {
    GGML_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += ggml_op_name(fusion->ops[j]);
    }
    return label;
}

struct ggml_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug) {
    ggml_metal_fusion_info * finfo = new ggml_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        ggml_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void ggml_metal_fusion_info_free(ggml_metal_fusion_info * finfo) {
    delete finfo;
}

bool ggml_metal_fusion_info_enabled(const ggml_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool ggml_metal_fusion_info_stats(const ggml_metal_fusion_info * finfo) {
    return finfo->stats;
}

int ggml_metal_fusion_info_debug(const ggml_metal_fusion_info * finfo) {
    return finfo->debug;
}

int ggml_metal_fusion_info_n_fusions(const ggml_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * ggml_metal_fusion_info_label(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t ggml_metal_fusion_info_count(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void ggml_metal_fusion_info_count_fusion(ggml_metal_fusion_info * finfo, const ggml_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - ggml_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void ggml_metal_fusion_info_set_enabled(ggml_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void ggml_metal_fusion_info_labels_init(ggml_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(ggml_metal_fusions.size(), 0);
    finfo->labels.reserve(ggml_metal_fusions.size());

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        finfo->labels.emplace_back(ggml_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void ggml_metal_fusion_info_stats_init(ggml_metal_fusion_info * finfo) {
    finfo->stats = true;
    ggml_metal_fusion_info_labels_init(finfo);
}

void ggml_metal_fusion_info_stats_reset(ggml_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int ggml_metal_fusion_info_stats_get(const ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool ggml_metal_fusion_check_memory_ranges(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy), so a source that is the same memory as the output is not an external read
    // source
    auto same_memory = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->data && b->data && a->data == b->data) {
            return true;
        }
        for (const ggml_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const ggml_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        return false;
    };

    auto nodes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }

        if (a->buffer != b->buffer) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const ggml_tensor * src, const ggml_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const ggml_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const ggml_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = nodes[j]->src[s];
                if (!src || src->op == GGML_OP_NONE || same_memory(src, dst)) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        GGML_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const ggml_metal_fusion * ggml_metal_fusion_next(
        const ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out) {
    const ggml_metal_fusion * res = nullptr;
    int best = 1;

    {
        static const bool dbg = getenv("GGML_METAL_INK14_DBG") != nullptr;
        const ggml_tensor * t = gf->nodes[node_idxs[idx]];
        if (dbg && t->op == GGML_OP_MUL_MAT && t->src[0]->ne[0] == 16 && t->ne[2] == 1) {
            std::string seq;
            for (int j = idx; j < n_idxs && j < idx + 9; ++j) {
                const ggml_tensor * u = gf->nodes[node_idxs[j]];
                seq += ggml_op_name(u->op); seq += "("; seq += u->name; seq += ") ";
            }
            fprintf(stderr, "ink14 seq mode %d: %s\n", (int) mode, seq.c_str());
        }
    }

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        const int n_ops = (int) fusion.ops.size();

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        for (int j = 0; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!ggml_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[GGML_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                GGML_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        if (mode == GGML_METAL_FUSION_FULL &&
                !ggml_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused, chaining patterns back-to-back. matching runs on the same filtered (view
// transparent) node sequence that the compute phase uses, so the returned count is the raw index
// span from idx to the last matched node (intermediate views are packed along).
int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {
    // a view node cannot start a pattern - pack it alone
    if (ggml_op_is_empty(gf->nodes[idx]->op)) {
        return 1;
    }

    // collect the non-view node indices starting at idx; 0-element tensors are included so
    // that empty graphs pack like their non-empty counterparts (see ggml_metal_fusion_filter_ops)
    int idxs[GGML_METAL_FUSION_MAX];
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < GGML_METAL_FUSION_MAX; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    if (n_idxs == 0) {
        return 1;
    }

    int total = 0;
    int i_f = 0;

    while (i_f < n_idxs && total < GGML_METAL_FUSION_MAX) {
        int len = 1;
        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, n_idxs, i_f, GGML_METAL_FUSION_STRUCTURAL, &len);
        if (!fusion || total + len > GGML_METAL_FUSION_MAX) {
            break;
        }

        total += len;
        i_f += len;
    }

    if (i_f == 0) {
        return 1;
    }

    // map the matched non-empty nodes back to the raw index span (views are included)
    return std::min(GGML_METAL_FUSION_MAX, idxs[i_f - 1] - idx + 1);
}
