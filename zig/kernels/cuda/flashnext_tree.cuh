// Shared POD descriptors for Flash Next c=1 tree verification and winning-path compaction (max 32 rows, 4 SMEM slots).
#pragma once
#include <stdint.h>

namespace fn_tree {

constexpr int MAX_ROWS = 32;
constexpr int MAX_SLOTS = 4;
constexpr int MAX_ATTN_LAYERS = 16;

struct Desc {
    int rows;
    int pos0;
    int max_depth;
    int max_slots;
    int parent[MAX_ROWS];
    int depth[MAX_ROWS];
    int dfs_order[MAX_ROWS];
    int dfs_save[MAX_ROWS];
    int dfs_load[MAX_ROWS];
    uint8_t anc[MAX_ROWS][MAX_ROWS];
};

static_assert(sizeof(Desc) == 1680, "FnTree::Desc size must match cuda_tree.zig");

struct KeepPath {
    int kept;
    int pos0;
    int pad0;
    int pad1;
    int path[MAX_ROWS];
};

static_assert(sizeof(KeepPath) == 144, "FnTree::KeepPath size must match cuda_tree.zig");

struct AttnKeep {
    unsigned long long kc[MAX_ATTN_LAYERS];
    unsigned long long vc[MAX_ATTN_LAYERS];
    unsigned long long ikc[MAX_ATTN_LAYERS];
    unsigned long long pooled[MAX_ATTN_LAYERS];
    unsigned long long ik_scale[MAX_ATTN_LAYERS];
    int n_layers;
    int kv_heads;
    int kv8;
    int pad;
};

static_assert(sizeof(AttnKeep) == 656, "FnTree::AttnKeep size must match cuda_tree.zig");

}  // namespace fn_tree
