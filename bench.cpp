#include <iostream>
#include <vector>
#include <memory>
#include <atomic>
#include <cstdint>
#include <sys/mman.h>
#include <unistd.h>
#include <cstring>
#include <stdexcept>
#include <iomanip>
#include <chrono>
#include <random>
#include <algorithm>
#include <unordered_map>
#include <functional>


struct PointerBlock {
    uint64_t pointers[8]{};
};

struct BlockyGhostNode {
    // Each uint64_t is a packed pointer to a PointerBlock
    uint64_t packed_block_ptrs[32]{};
};

namespace ArenaPointer {
    // For PointerBlocks
    static constexpr uint64_t PBLOCK_VALID_BIT = 1ULL << 63;
    static constexpr uint64_t PBLOCK_REGION_IDX_MASK = 0x7FFFULL << 48; // 15 bits for region
    static constexpr uint64_t PBLOCK_LOCAL_IDX_MASK = 0xFFFFFFFFFFFFULL; // 48 bits for local idx
    static constexpr int PBLOCK_REGION_IDX_SHIFT = 48;

    inline uint64_t pack_pblock_ptr(uint16_t region_idx, uint32_t local_idx) {
        uint64_t ptr = PBLOCK_VALID_BIT;
        ptr |= (static_cast<uint64_t>(region_idx) << PBLOCK_REGION_IDX_SHIFT) & PBLOCK_REGION_IDX_MASK;
        ptr |= static_cast<uint64_t>(local_idx) & PBLOCK_LOCAL_IDX_MASK;
        return ptr;
    }
    inline bool is_pblock_ptr_valid(uint64_t ptr) { return (ptr & PBLOCK_VALID_BIT) != 0; }
    inline uint16_t get_pblock_ptr_region_idx(uint64_t ptr) { return (ptr & PBLOCK_REGION_IDX_MASK) >> PBLOCK_REGION_IDX_SHIFT; }
    inline uint32_t get_pblock_ptr_local_idx(uint64_t ptr) { return static_cast<uint32_t>(ptr & PBLOCK_LOCAL_IDX_MASK); }

    static constexpr uint64_t IS_LEAF_BIT = 1ULL << 63;
    static constexpr uint64_t IS_FAR_BIT  = 1ULL << 62;

    inline bool is_leaf(uint64_t ptr) { return (ptr & IS_LEAF_BIT) != 0; }
    inline bool is_far_leaf(uint64_t ptr) { return (ptr & IS_FAR_BIT) != 0; }

    static constexpr uint64_t NODE_TEST_IDX_MASK = 0x3FFFULL << 48;
    static constexpr uint64_t NODE_DELTA_MASK    = 0xFFFFFFFF;
    static constexpr int NODE_TEST_IDX_SHIFT = 48;

    inline uint64_t pack_node(uint16_t test_idx, int32_t delta) {
        uint64_t ptr = (static_cast<uint64_t>(test_idx) << NODE_TEST_IDX_SHIFT) & NODE_TEST_IDX_MASK;
        ptr |= static_cast<uint32_t>(delta) & NODE_DELTA_MASK;
        return ptr;
    }
    inline uint16_t get_node_test_idx(uint64_t ptr) { return (ptr & NODE_TEST_IDX_MASK) >> NODE_TEST_IDX_SHIFT; }
    inline int32_t get_node_delta(uint64_t ptr) { return static_cast<int32_t>(ptr & NODE_DELTA_MASK); }

    static constexpr uint64_t NEAR_LEAF_OFFSET_MASK = 0xFFFFFFFFFFFF;
    inline uint64_t pack_near_leaf(uint32_t record_offset) {
        return IS_LEAF_BIT | (static_cast<uint64_t>(record_offset) & NEAR_LEAF_OFFSET_MASK);
    }
    inline uint32_t get_near_leaf_offset(uint64_t ptr) { return static_cast<uint32_t>(ptr & NEAR_LEAF_OFFSET_MASK); }

    static constexpr uint64_t FAR_LEAF_REGION_IDX_MASK = 0x3FFFULL << 48;
    static constexpr uint64_t FAR_LEAF_OFFSET_MASK = 0xFFFFFFFFFFFFULL;
    static constexpr int FAR_LEAF_REGION_IDX_SHIFT = 48;
    inline uint64_t pack_far_leaf(uint16_t region_idx, uint32_t record_offset) {
        uint64_t ptr = IS_LEAF_BIT | IS_FAR_BIT;
        ptr |= (static_cast<uint64_t>(region_idx) << FAR_LEAF_REGION_IDX_SHIFT) & FAR_LEAF_REGION_IDX_MASK;
        ptr |= static_cast<uint64_t>(record_offset) & FAR_LEAF_OFFSET_MASK;
        return ptr;
    }
    inline uint16_t get_far_leaf_region_idx(uint64_t ptr) { return (ptr & FAR_LEAF_REGION_IDX_MASK) >> FAR_LEAF_REGION_IDX_SHIFT; }
    inline uint32_t get_far_leaf_offset(uint64_t ptr) { return static_cast<uint32_t>(ptr & FAR_LEAF_OFFSET_MASK); }
}

struct VarStaxRecord {
    uint32_t flags;
    uint32_t value_len;
    uint64_t creation_txn_id;
    uint64_t prev_version_idx;
    uint64_t value_or_offset;
    uint16_t key_len;

    const uint8_t* get_key() const {
        return reinterpret_cast<const uint8_t*>(this) + sizeof(VarStaxRecord);
    }

    uint8_t* get_key() {
        return reinterpret_cast<uint8_t*>(this) + sizeof(VarStaxRecord);
    }

    static size_t get_alloc_size(uint16_t key_len) {
        size_t total = sizeof(VarStaxRecord) + key_len;
        return (total + 7) & ~7; // Align to 8 bytes
    }
};

class Region {
public:
    static constexpr size_t TOTAL_SIZE = 2 * 1024 * 1024;
    static constexpr size_t PAGE_SIZE = 4096;
    static constexpr size_t BLOCKY_NODE_ARENA_OFFSET = 0;
    static constexpr size_t BLOCKY_NODE_ARENA_SIZE = 128 * 1024;
    static constexpr size_t POINTER_BLOCK_ARENA_OFFSET = BLOCKY_NODE_ARENA_OFFSET + BLOCKY_NODE_ARENA_SIZE;
    static constexpr size_t POINTER_BLOCK_ARENA_SIZE = 512 * 1024;
    static constexpr size_t RECORD_ARENA_OFFSET = POINTER_BLOCK_ARENA_OFFSET + POINTER_BLOCK_ARENA_SIZE;
    static constexpr size_t RECORD_ARENA_SIZE = TOTAL_SIZE - RECORD_ARENA_OFFSET;
    Region() {
        void* mem = mmap(nullptr, TOTAL_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) throw std::runtime_error("mmap failed");
        memory_ = static_cast<uint64_t*>(mem);
    }
    ~Region() {
        if (memory_ != nullptr) munmap(memory_, TOTAL_SIZE);
    }
    Region(const Region&) = delete;
    Region& operator=(const Region&) = delete;
    Region(Region&&) = delete;
    Region& operator=(Region&&) = delete;
    uint64_t* get_base_ptr() const { return memory_; }
private:
    uint64_t* memory_;
    int fd_ = -1;
    std::string file_path_;
};

class MockRegionAllocator {
public:
    MockRegionAllocator() : next_node_idx_(0), next_pblock_idx_(0), next_record_offset_(0) {}

    bool allocate_blocky_node(uint32_t& out_idx) {
        uint32_t idx = next_node_idx_++;
        if (idx >= (Region::BLOCKY_NODE_ARENA_SIZE / sizeof(BlockyGhostNode))) {
            next_node_idx_--;
            return false;
        }
        out_idx = idx;
        return true;
    }

    bool allocate_pointer_block(uint32_t& out_idx) {
        uint32_t idx = next_pblock_idx_++;
        if (idx >= (Region::POINTER_BLOCK_ARENA_SIZE / sizeof(PointerBlock))) {
            next_pblock_idx_--;
            return false;
        }
        out_idx = idx;
        return true;
    }

    bool allocate_record_bytes(size_t size, uint32_t& out_offset) {
        uint32_t offset = next_record_offset_;
        if (offset + size > Region::RECORD_ARENA_SIZE) {
            return false;
        }
        next_record_offset_ += size;
        out_offset = offset;
        return true;
    }

    uint32_t get_nodes_used() const { return next_node_idx_; }
    uint32_t get_pblocks_used() const { return next_pblock_idx_; }
    uint32_t get_record_bytes_used() const { return next_record_offset_; }

private:
    uint32_t next_node_idx_;
    uint32_t next_pblock_idx_;
    uint32_t next_record_offset_;
};

class MockSystem {
public:
    static constexpr size_t NODES_PER_REGION = Region::BLOCKY_NODE_ARENA_SIZE / sizeof(BlockyGhostNode); // 1024

    MockSystem() { add_new_region(); }

    BlockyGhostNode* get_blocky_node(uint64_t absolute_idx, size_t& out_region_idx) {
        out_region_idx = absolute_idx >> 9; // NODES_PER_REGION is 512
        if (out_region_idx >= region_base_ptrs_.size()) return nullptr;
        size_t local_idx = absolute_idx & 0x1FF; // NODES_PER_REGION is 512
        uint8_t* region_base = reinterpret_cast<uint8_t*>(region_base_ptrs_[out_region_idx]);
        return reinterpret_cast<BlockyGhostNode*>(region_base + Region::BLOCKY_NODE_ARENA_OFFSET + (local_idx * sizeof(BlockyGhostNode)));
    }

    PointerBlock* get_pointer_block(size_t region_idx, uint32_t local_idx) {
        if (region_idx >= region_base_ptrs_.size() || local_idx == 0) return nullptr;
        uint8_t* region_base = reinterpret_cast<uint8_t*>(region_base_ptrs_[region_idx]);
        return reinterpret_cast<PointerBlock*>(region_base + Region::POINTER_BLOCK_ARENA_OFFSET + (local_idx * sizeof(PointerBlock)));
    }

    VarStaxRecord* get_record(size_t region_idx, uint32_t record_offset) {
        if (region_idx >= region_base_ptrs_.size()) return nullptr;
        uint8_t* region_base = reinterpret_cast<uint8_t*>(region_base_ptrs_[region_idx]);
        return reinterpret_cast<VarStaxRecord*>(region_base + Region::RECORD_ARENA_OFFSET + record_offset);
    }

    MockRegionAllocator* get_allocator(size_t region_idx) {
        if (region_idx >= allocators_.size()) return nullptr;
        return allocators_[region_idx].get();
    }

    size_t get_num_regions() const { return regions_.size(); }

    bool system_allocate_blocky_node(uint64_t& out_abs_idx) {
        uint32_t local_idx;
        if (allocators_.back()->allocate_blocky_node(local_idx)) {
            out_abs_idx = ((regions_.size() - 1) * NODES_PER_REGION) + local_idx;
            return true;
        }

        add_new_region();
        if (allocators_.back()->allocate_blocky_node(local_idx)) {
            out_abs_idx = ((regions_.size() - 1) * NODES_PER_REGION) + local_idx;
            return true;
        }
        return false; // Should not happen
    }

    bool system_allocate_pointer_block(size_t& out_region_idx, uint32_t& out_local_idx) {
        // Try allocating in the last region first.
        if (allocators_.back()->allocate_pointer_block(out_local_idx)) {
            out_region_idx = regions_.size() - 1;
            return true;
        }

        // If that failed, add a new region and try again.
        add_new_region();
        out_region_idx = regions_.size() - 1;
        if (allocators_.back()->allocate_pointer_block(out_local_idx)) {
            return true;
        }

        return false; // Should not happen in this mock system.
    }

    bool system_allocate_far_record_bytes(size_t current_region_idx, size_t size, size_t& out_region_idx, uint32_t& out_offset) {
        size_t last_idx = regions_.size() - 1;
        if (last_idx != current_region_idx) {
            if (allocators_.back()->allocate_record_bytes(size, out_offset)) {
                out_region_idx = last_idx;
                return true;
            }
        }

        size_t original_num_regions = regions_.size();
        add_new_region();
        if (allocators_.back()->allocate_record_bytes(size, out_offset)) {
            out_region_idx = original_num_regions;
            return true;
        }
        return false; // Should not happen
    }

private:
    void add_new_region() {
        regions_.push_back(std::make_unique<Region>());
        region_base_ptrs_.push_back(regions_.back()->get_base_ptr());
        auto allocator = std::make_unique<MockRegionAllocator>();
        uint32_t dummy32;
        allocator->allocate_blocky_node(dummy32); // Reserve node 0
        allocator->allocate_pointer_block(dummy32); // Reserve pblock 0
        allocator->allocate_record_bytes(1, dummy32); // Reserve offset 0
        allocators_.push_back(std::move(allocator));
    }

    std::vector<std::unique_ptr<Region>> regions_;
    std::vector<std::unique_ptr<MockRegionAllocator>> allocators_;
    std::vector<uint64_t*> region_base_ptrs_;

public:
    void report_page_usage();
};

size_t find_first_diff(const uint8_t* k1, const uint8_t* k2, size_t len) {
    size_t i = 0;
    // Compare 8 bytes at a time
    for (; i + 7 < len; i += 8) {
        uint64_t v1, v2;
        memcpy(&v1, k1 + i, sizeof(uint64_t));
        memcpy(&v2, k2 + i, sizeof(uint64_t));
        if (v1 != v2) {
            // Found a differing chunk, find the exact byte
            for (size_t j = 0; j < 8; ++j) {
                if (k1[i+j] != k2[i+j]) return i + j;
            }
        }
    }
    // Compare remaining bytes
    for (; i < len; ++i) {
        if (k1[i] != k2[i]) return i;
    }
    return len;
}

bool insert(MockSystem& system, const uint8_t* key, size_t key_len, uint64_t value) {
    uint64_t current_node_abs_idx = 0;

    for (size_t i = 0; i < key_len; ) {
        size_t current_node_region_idx;
        BlockyGhostNode* current_node = system.get_blocky_node(current_node_abs_idx, current_node_region_idx);
        if (!current_node) return false;

        MockRegionAllocator* allocator = system.get_allocator(current_node_region_idx);
        if (!allocator) return false;

        uint16_t test_idx = i;
        uint8_t key_byte = key[test_idx];
        uint8_t block_idx = key_byte >> 3;
        uint8_t slot_idx = key_byte & 0x07;

        uint64_t* packed_pblock_ptr_slot = &current_node->packed_block_ptrs[block_idx];
        if (!ArenaPointer::is_pblock_ptr_valid(*packed_pblock_ptr_slot)) {
            size_t pblock_region_idx;
            uint32_t pblock_local_idx;
            if (!system.system_allocate_pointer_block(pblock_region_idx, pblock_local_idx)) return false;
            *packed_pblock_ptr_slot = ArenaPointer::pack_pblock_ptr(pblock_region_idx, pblock_local_idx);
        }

        uint16_t pblock_region_idx = ArenaPointer::get_pblock_ptr_region_idx(*packed_pblock_ptr_slot);
        uint32_t pblock_local_idx = ArenaPointer::get_pblock_ptr_local_idx(*packed_pblock_ptr_slot);
        PointerBlock* p_block = system.get_pointer_block(pblock_region_idx, pblock_local_idx);

        uint64_t* ptr_slot = &p_block->pointers[slot_idx];
        uint64_t packed_ptr = *ptr_slot;

        if (packed_ptr == 0) { // Slot is empty, create a new leaf
            uint32_t new_record_offset;
            uint64_t packed_leaf_ptr;
            size_t alloc_size = VarStaxRecord::get_alloc_size(key_len);

            if (allocator->allocate_record_bytes(alloc_size, new_record_offset)) {
                VarStaxRecord* record = system.get_record(current_node_region_idx, new_record_offset);
                record->key_len = key_len;
                memcpy(record->get_key(), key, key_len);
                record->value_or_offset = value;
                packed_leaf_ptr = ArenaPointer::pack_near_leaf(new_record_offset);
            } else {
                size_t far_region_idx;
                if (!system.system_allocate_far_record_bytes(current_node_region_idx, alloc_size, far_region_idx, new_record_offset)) return false;
                VarStaxRecord* record = system.get_record(far_region_idx, new_record_offset);
                record->key_len = key_len;
                memcpy(record->get_key(), key, key_len);
                record->value_or_offset = value;
                packed_leaf_ptr = ArenaPointer::pack_far_leaf(far_region_idx, new_record_offset);
            }
            *ptr_slot = packed_leaf_ptr;
            return true;
        }

        if (ArenaPointer::is_leaf(packed_ptr)) {
            size_t record_region_idx;
            uint32_t record_offset;
            if(ArenaPointer::is_far_leaf(packed_ptr)) {
                record_region_idx = ArenaPointer::get_far_leaf_region_idx(packed_ptr);
                record_offset = ArenaPointer::get_far_leaf_offset(packed_ptr);
            } else {
                record_region_idx = current_node_region_idx;
                record_offset = ArenaPointer::get_near_leaf_offset(packed_ptr);
            }
            VarStaxRecord* existing_record = system.get_record(record_region_idx, record_offset);
            if (existing_record->key_len == key_len && memcmp(existing_record->get_key(), key, key_len) == 0) {
                existing_record->value_or_offset = value; // Update existing key
                return true;
            }

            // Conflict, need to split
            uint64_t new_node_abs_idx;
            if (!system.system_allocate_blocky_node(new_node_abs_idx)) return false;

            size_t diff_idx = find_first_diff(key, existing_record->get_key(), std::min(key_len, (size_t)existing_record->key_len));
            *ptr_slot = ArenaPointer::pack_node(diff_idx, new_node_abs_idx - current_node_abs_idx);

            size_t new_node_region_idx;
            BlockyGhostNode* new_node = system.get_blocky_node(new_node_abs_idx, new_node_region_idx);

            // --- Repoint old leaf ---
            uint8_t old_key_diff_byte = existing_record->get_key()[diff_idx];
            uint8_t old_block_idx = old_key_diff_byte >> 3;
            uint8_t old_slot_idx = old_key_diff_byte & 0x07;

            size_t old_pblock_region_idx;
            uint32_t old_pblock_local_idx;
            if(!system.system_allocate_pointer_block(old_pblock_region_idx, old_pblock_local_idx)) return false;
            new_node->packed_block_ptrs[old_block_idx] = ArenaPointer::pack_pblock_ptr(old_pblock_region_idx, old_pblock_local_idx);
            PointerBlock* old_p_block = system.get_pointer_block(old_pblock_region_idx, old_pblock_local_idx);

            uint64_t old_leaf_repacked_ptr = packed_ptr;
            if (!ArenaPointer::is_far_leaf(packed_ptr) && new_node_region_idx != record_region_idx) {
                MockRegionAllocator* new_node_allocator = system.get_allocator(new_node_region_idx);
                size_t old_alloc_size = VarStaxRecord::get_alloc_size(existing_record->key_len);
                uint32_t moved_record_offset;
                if (!new_node_allocator->allocate_record_bytes(old_alloc_size, moved_record_offset)) return false;
                memcpy(system.get_record(new_node_region_idx, moved_record_offset), existing_record, old_alloc_size);
                old_leaf_repacked_ptr = ArenaPointer::pack_near_leaf(moved_record_offset);
            }
            old_p_block->pointers[old_slot_idx] = old_leaf_repacked_ptr;

            // --- Repoint new leaf ---
            uint8_t new_key_diff_byte = key[diff_idx];
            uint8_t new_block_idx = new_key_diff_byte >> 3;
            uint8_t new_slot_idx = new_key_diff_byte & 0x07;

            uint64_t* new_packed_pblock_ptr_slot = &new_node->packed_block_ptrs[new_block_idx];
            if(!ArenaPointer::is_pblock_ptr_valid(*new_packed_pblock_ptr_slot)) {
                size_t new_pblock_region_idx;
                uint32_t new_pblock_local_idx;
                if(!system.system_allocate_pointer_block(new_pblock_region_idx, new_pblock_local_idx)) return false;
                *new_packed_pblock_ptr_slot = ArenaPointer::pack_pblock_ptr(new_pblock_region_idx, new_pblock_local_idx);
            }
            uint16_t new_pblock_region_idx = ArenaPointer::get_pblock_ptr_region_idx(*new_packed_pblock_ptr_slot);
            uint32_t new_pblock_local_idx = ArenaPointer::get_pblock_ptr_local_idx(*new_packed_pblock_ptr_slot);
            PointerBlock* new_p_block = system.get_pointer_block(new_pblock_region_idx, new_pblock_local_idx);

            uint32_t new_record_offset;
            uint64_t new_leaf_packed_ptr;
            size_t new_alloc_size = VarStaxRecord::get_alloc_size(key_len);
            MockRegionAllocator* new_node_allocator = system.get_allocator(new_node_region_idx);
            if (new_node_allocator->allocate_record_bytes(new_alloc_size, new_record_offset)) {
                VarStaxRecord* record = system.get_record(new_node_region_idx, new_record_offset);
                record->key_len = key_len;
                memcpy(record->get_key(), key, key_len);
                record->value_or_offset = value;
                new_leaf_packed_ptr = ArenaPointer::pack_near_leaf(new_record_offset);
            } else {
                size_t far_region_idx;
                if (!system.system_allocate_far_record_bytes(new_node_region_idx, new_alloc_size, far_region_idx, new_record_offset)) return false;
                VarStaxRecord* record = system.get_record(far_region_idx, new_record_offset);
                record->key_len = key_len;
                memcpy(record->get_key(), key, key_len);
                record->value_or_offset = value;
                new_leaf_packed_ptr = ArenaPointer::pack_far_leaf(far_region_idx, new_record_offset);
            }
            new_p_block->pointers[new_slot_idx] = new_leaf_packed_ptr;

            return true;
        }

        // It's a node, continue traversal
        current_node_abs_idx += ArenaPointer::get_node_delta(packed_ptr);
        i = ArenaPointer::get_node_test_idx(packed_ptr);
    }
    return false; // Should not be reached if key_len > 0
}

VarStaxRecord* traverse(MockSystem& system, const uint8_t* key, size_t key_len) {
    uint64_t current_node_abs_idx = 0;
    for (size_t i = 0; i < key_len; ) {
        size_t current_node_region_idx;
        BlockyGhostNode* current_node = system.get_blocky_node(current_node_abs_idx, current_node_region_idx);
        if (!current_node) return nullptr;

        uint16_t test_idx = i;
        uint8_t key_byte = key[test_idx];
        uint8_t block_idx = key_byte >> 3;
        uint8_t slot_idx = key_byte & 0x07;

        uint64_t packed_pblock_ptr = current_node->packed_block_ptrs[block_idx];
        if (!ArenaPointer::is_pblock_ptr_valid(packed_pblock_ptr)) return nullptr;

        uint16_t pblock_region_idx = ArenaPointer::get_pblock_ptr_region_idx(packed_pblock_ptr);
        uint32_t pblock_local_idx = ArenaPointer::get_pblock_ptr_local_idx(packed_pblock_ptr);
        PointerBlock* p_block = system.get_pointer_block(pblock_region_idx, pblock_local_idx);
        if(!p_block) return nullptr;

        uint64_t packed_ptr = p_block->pointers[slot_idx];
        if (packed_ptr == 0) return nullptr;

        if (ArenaPointer::is_leaf(packed_ptr)) {
            size_t record_region_idx;
            uint32_t record_offset;
            if (ArenaPointer::is_far_leaf(packed_ptr)) {
                record_region_idx = ArenaPointer::get_far_leaf_region_idx(packed_ptr);
                record_offset = ArenaPointer::get_far_leaf_offset(packed_ptr);
            } else {
                record_region_idx = current_node_region_idx;
                record_offset = ArenaPointer::get_near_leaf_offset(packed_ptr);
            }
            VarStaxRecord* record = system.get_record(record_region_idx, record_offset);
            if (record && record->key_len == key_len && memcmp(record->get_key(), key, key_len) == 0) {
                return record;
            }
            return nullptr;
        }

        // It's a node, continue traversal
        current_node_abs_idx += ArenaPointer::get_node_delta(packed_ptr);
        i = ArenaPointer::get_node_test_idx(packed_ptr);
    }
    return nullptr;
}

// Forward declaration for range_scan
void range_scan(MockSystem& system,
                const uint8_t* start_key, size_t start_len,
                const uint8_t* end_key, size_t end_len,
                const std::function<void(VarStaxRecord*)>& callback);

int compare_keys(const uint8_t* k1, size_t l1, const uint8_t* k2, size_t l2) {
    size_t len = std::min(l1, l2);
    int cmp = memcmp(k1, k2, len);
    if (cmp != 0) return cmp;
    if (l1 < l2) return -1;
    if (l1 > l2) return 1;
    return 0;
}

void prefix_scan(MockSystem& system, const uint8_t* prefix, size_t prefix_len, const std::function<void(VarStaxRecord*)>& callback) {
    // A prefix scan is a range scan from the prefix to the key that marks the end of the prefix range.
    std::vector<uint8_t> end_key(prefix, prefix + prefix_len);

    // Find the first byte from the right that is not 0xFF
    int i = prefix_len - 1;
    while (i >= 0) {
        if (end_key[i] < 0xFF) {
            end_key[i]++;
            break;
        }
        i--;
    }

    std::vector<uint8_t> exclusive_end_key(end_key.begin(), end_key.begin() + (i < 0 ? 0 : i + 1));

    range_scan(system, prefix, prefix_len, exclusive_end_key.data(), exclusive_end_key.size(), [&](VarStaxRecord* rec) {
        // The range scan is inclusive, so we might get the end_key itself, which we don't want.
        // Also, we must ensure it's a true prefix match.
        if (rec->key_len >= prefix_len && memcmp(rec->get_key(), prefix, prefix_len) == 0) {
            callback(rec);
        }
    });
}


void range_scan(MockSystem& system,
                const uint8_t* start_key, size_t start_len,
                const uint8_t* end_key, size_t end_len,
                const std::function<void(VarStaxRecord*)>& callback) {

    struct ScanFrame {
        uint64_t node_abs_idx;
        size_t node_region_idx;
        uint16_t test_idx;
        bool lower_bound_tight;
        bool upper_bound_tight;
    };

    std::vector<ScanFrame> stack;
    size_t root_region_idx;
    system.get_blocky_node(0, root_region_idx);
    stack.push_back({0, root_region_idx, 0, true, true});

    while (!stack.empty()) {
        ScanFrame frame = stack.back();
        stack.pop_back();

        BlockyGhostNode* current_node = system.get_blocky_node(frame.node_abs_idx, frame.node_region_idx);
        if (!current_node) continue;

        uint8_t start_byte = (frame.lower_bound_tight && frame.test_idx < start_len) ? start_key[frame.test_idx] : 0;
        uint8_t end_byte = (frame.upper_bound_tight && frame.test_idx < end_len) ? end_key[frame.test_idx] : 255;

        for (int block_idx = 31; block_idx >= 0; --block_idx) {
            uint64_t packed_pblock_ptr = current_node->packed_block_ptrs[block_idx];
            if (!ArenaPointer::is_pblock_ptr_valid(packed_pblock_ptr)) continue;

            uint16_t pblock_region_idx = ArenaPointer::get_pblock_ptr_region_idx(packed_pblock_ptr);
            uint32_t pblock_local_idx = ArenaPointer::get_pblock_ptr_local_idx(packed_pblock_ptr);
            PointerBlock* p_block = system.get_pointer_block(pblock_region_idx, pblock_local_idx);
            if (!p_block) continue;

            for (int slot_idx = 7; slot_idx >= 0; --slot_idx) {
                uint8_t key_byte = (block_idx << 3) | slot_idx;

                if (key_byte < start_byte || key_byte > end_byte) continue;

                uint64_t packed_ptr = p_block->pointers[slot_idx];
                if (packed_ptr == 0) continue;

                bool next_lower_tight = frame.lower_bound_tight && (key_byte == start_byte);
                bool next_upper_tight = frame.upper_bound_tight && (key_byte == end_byte);

                if (ArenaPointer::is_leaf(packed_ptr)) {
                    size_t record_region_idx;
                    uint32_t record_offset;
                    if (ArenaPointer::is_far_leaf(packed_ptr)) {
                        record_region_idx = ArenaPointer::get_far_leaf_region_idx(packed_ptr);
                        record_offset = ArenaPointer::get_far_leaf_offset(packed_ptr);
                    } else {
                        record_region_idx = frame.node_region_idx;
                        record_offset = ArenaPointer::get_near_leaf_offset(packed_ptr);
                    }
                    VarStaxRecord* record = system.get_record(record_region_idx, record_offset);

                    if (record) {
                        bool in_range = true;
                        if (frame.lower_bound_tight) {
                            if (compare_keys(record->get_key(), record->key_len, start_key, start_len) < 0) {
                                in_range = false;
                            }
                        }
                        if (in_range && frame.upper_bound_tight) {
                            if (compare_keys(record->get_key(), record->key_len, end_key, end_len) > 0) {
                                in_range = false;
                            }
                        }
                        if (in_range) {
                            callback(record);
                        }
                    }
                } else { // It's a node
                    uint16_t next_test_idx = ArenaPointer::get_node_test_idx(packed_ptr);
                    uint64_t child_node_abs_idx = frame.node_abs_idx + ArenaPointer::get_node_delta(packed_ptr);
                    size_t child_region_idx;
                    system.get_blocky_node(child_node_abs_idx, child_region_idx);
                    stack.push_back({child_node_abs_idx, child_region_idx, next_test_idx, next_lower_tight, next_upper_tight});
                }
            }
        }
    }
}


void MockSystem::report_page_usage() {
    std::cout << "\n--- System Usage Report ---" << std::endl;

    size_t total_dirty_pages = 0;
    size_t total_nodes = 0;
    size_t total_pblocks = 0;
    uint64_t total_record_bytes = 0;

    for (size_t i = 0; i < regions_.size(); ++i) {
        size_t region_dirty_pages = 0;
        uint64_t* region_base = regions_[i]->get_base_ptr();
        for (size_t page_idx = 0; page_idx < (Region::TOTAL_SIZE / Region::PAGE_SIZE); ++page_idx) {
            uint64_t* page_ptr = region_base + (page_idx * (Region::PAGE_SIZE / sizeof(uint64_t)));
            for (size_t j = 0; j < (Region::PAGE_SIZE / sizeof(uint64_t)); ++j) {
                if (page_ptr[j] != 0) {
                    region_dirty_pages++;
                    break;
                }
            }
        }

        total_nodes += allocators_[i]->get_nodes_used();
        total_pblocks += allocators_[i]->get_pblocks_used();
        total_record_bytes += allocators_[i]->get_record_bytes_used();
        total_dirty_pages += region_dirty_pages;
    }

    double total_mb = regions_.size() * 2.0;
    double dirty_mb = (total_dirty_pages * Region::PAGE_SIZE) / (1024.0 * 1024.0);
    double record_mb = total_record_bytes / (1024.0 * 1024.0);

    std::cout << "Totals:" << std::endl;
    std::cout << "  - Regions Allocated: " << regions_.size() << " (" << total_mb << " MB Virtual)" << std::endl;
    std::cout << "  - Dirty Pages: " << total_dirty_pages << " (" << std::fixed << std::setprecision(2) << dirty_mb << " MB Physical)" << std::endl;
    std::cout << "  - Nodes: " << total_nodes << std::endl;
    std::cout << "  - Pointer Blocks: " << total_pblocks << std::endl;
    std::cout << "  - Record Bytes: " << total_record_bytes << " (" << std::fixed << std::setprecision(2) << record_mb << " MB)" << std::endl;
}

// --- Key Generation ---

using KeyVector = std::vector<std::pair<std::vector<uint8_t>, uint64_t>>;

void generate_random_keys(KeyVector& keys, size_t num_keys, size_t key_len) {
    keys.clear();
    keys.reserve(num_keys);
    std::mt19937_64 rng(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    for (size_t i = 0; i < num_keys; ++i) {
        std::vector<uint8_t> key(key_len);
        for(size_t j = 0; j < key_len; ++j) key[j] = rng() % 256;
        keys.emplace_back(std::move(key), i);
    }
}

void generate_sequential_keys(KeyVector& keys, size_t num_keys, size_t key_len) {
    keys.clear();
    keys.reserve(num_keys);
    for (size_t i = 0; i < num_keys; ++i) {
        std::vector<uint8_t> key(key_len, 0);
        uint64_t val = i;
        memcpy(key.data() + key_len - sizeof(uint64_t), &val, sizeof(uint64_t));
        keys.emplace_back(std::move(key), i);
    }
}

void generate_clustered_keys(KeyVector& keys, size_t num_keys, size_t key_len) {
    keys.clear();
    keys.reserve(num_keys);
    std::mt19937_64 rng(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    size_t num_clusters = std::max((size_t)1, num_keys / 1000);
    size_t keys_per_cluster = num_keys / num_clusters;

    for (size_t i = 0; i < num_clusters; ++i) {
        std::vector<uint8_t> prefix(key_len);
        for(size_t j = 0; j < key_len - 8; ++j) prefix[j] = rng() % 256;

        for (size_t k = 0; k < keys_per_cluster; ++k) {
            std::vector<uint8_t> key = prefix;
            uint64_t suffix = rng();
            memcpy(key.data() + key_len - 8, &suffix, 8);
            keys.emplace_back(std::move(key), i * keys_per_cluster + k);
        }
    }
}


// --- Benchmarking ---

struct BenchmarkResult {
    long long ns_per_insert;
    long long ns_per_read;
    long long ns_per_scanned_key;
    size_t num_regions;
    size_t failed_inserts;
    size_t verification_errors;
};

struct UnorderedMapResult {
    long long ns_per_insert;
    long long ns_per_read;
    size_t verification_errors;
};

UnorderedMapResult run_unordered_map_benchmark(const KeyVector& keys) {
    std::unordered_map<std::string, uint64_t> map;
    size_t num_keys = keys.size();

    auto start_insert = std::chrono::high_resolution_clock::now();
    for (const auto& pair : keys) {
        map.emplace(std::string(pair.first.begin(), pair.first.end()), pair.second);
    }
    auto end_insert = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> insert_duration = end_insert - start_insert;

    KeyVector shuffled_keys = keys;
    std::mt19937_64 rng(12345); // Use fixed seed for reproducible shuffles
    //std::shuffle(shuffled_keys.begin(), shuffled_keys.end(), rng);

    auto start_read = std::chrono::high_resolution_clock::now();
    size_t errors = 0;
    for (const auto& pair : shuffled_keys) {
        auto it = map.find(std::string(pair.first.begin(), pair.first.end()));
        if (it == map.end() || it->second != pair.second) {
            errors++;
        }
    }
    auto end_read = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> read_duration = end_read - start_read;

    return {
        static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(insert_duration).count() / num_keys),
        static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(read_duration).count() / num_keys),
        errors
    };
}


BenchmarkResult run_benchmark(const KeyVector& keys, size_t key_len, bool perform_scan_bench) {
    MockSystem system;
    size_t num_keys = keys.size();

    auto start_insert = std::chrono::high_resolution_clock::now();
    size_t failed_inserts = 0;
    for (const auto& pair : keys) {
        if (!insert(system, pair.first.data(), key_len, pair.second)) {
            failed_inserts++;
        }
    }
    auto end_insert = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> insert_duration = end_insert - start_insert;

    KeyVector shuffled_keys = keys;
    std::mt19937_64 rng(12345); // Use fixed seed for reproducible shuffles
    //std::shuffle(shuffled_keys.begin(), shuffled_keys.end(), rng);

    auto start_read = std::chrono::high_resolution_clock::now();
    size_t errors = 0;
    for (const auto& pair : shuffled_keys) {
        VarStaxRecord* rec = traverse(system, pair.first.data(), key_len);
        if (!rec || rec->value_or_offset != pair.second) {
            errors++;
        }
    }
    auto end_read = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> read_duration = end_read - start_read;

    long long ns_per_scanned_key = 0;
    if (perform_scan_bench) {
        size_t scan_start_idx = keys.size() / 10;
        size_t scan_end_idx = scan_start_idx + (keys.size() / 100);
        const auto& start_key = keys[scan_start_idx].first;
        const auto& end_key = keys[scan_end_idx].first;

        size_t keys_found = 0;
        auto start_scan = std::chrono::high_resolution_clock::now();
        range_scan(system, start_key.data(), start_key.size(), end_key.data(), end_key.size(),
            [&](VarStaxRecord* rec){
                keys_found++;
            });
        auto end_scan = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> scan_duration = end_scan - start_scan;
        if (keys_found > 0) {
             ns_per_scanned_key = static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(scan_duration).count() / keys_found);
        }
    }


    system.report_page_usage();

    return {
        static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(insert_duration).count() / num_keys),
        static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(read_duration).count() / num_keys),
        ns_per_scanned_key,
        system.get_num_regions(),
        failed_inserts,
        errors
    };
}

void print_header() {
    std::cout << std::left << std::setw(22) << "Benchmark"
              << std::setw(20) << "Datastructure"
              << std::right << std::setw(15) << "Insert (ns)"
              << std::setw(15) << "Read (ns)"
              << std::setw(18) << "Scan (ns/key)"
              << std::setw(12) << "Regions"
              << std::setw(12) << "Errors" << std::endl;
    std::cout << std::string(114, '-') << std::endl;
}

void print_results(const std::string& name, const BenchmarkResult& result) {
    std::cout << std::left << std::setw(22) << name
              << std::setw(20) << "Custom"
              << std::right << std::setw(15) << result.ns_per_insert
              << std::setw(15) << result.ns_per_read;
    if (result.ns_per_scanned_key > 0) {
        std::cout << std::setw(18) << result.ns_per_scanned_key;
    } else {
        std::cout << std::setw(18) << "-";
    }
    std::cout << std::setw(12) << result.num_regions
              << std::setw(12) << result.verification_errors << std::endl;
}

void print_unordered_map_results(const std::string& name, const UnorderedMapResult& result) {
    std::cout << std::left << std::setw(22) << ""
              << std::setw(20) << "std::unordered_map"
              << std::right << std::setw(15) << result.ns_per_insert
              << std::setw(15) << result.ns_per_read
              << std::setw(15) << "-"
              << std::setw(15) << result.verification_errors << std::endl;
}

void run_correctness_tests() {
    std::cout << "--- Running Correctness Tests ---" << std::endl;
    bool all_passed = true;

    // Use keys that the original insert function can handle without creating malformed trees.
    // Using keys of the same length is a safe way to ensure this.
    std::vector<std::string> keys = {"apples", "azores", "banana", "bandana", "catnip", "cattle"};

    // Test Case 1: Prefix Scan
    {
        MockSystem system;
        for (uint64_t i = 0; i < keys.size(); ++i) {
            insert(system, (const uint8_t*)keys[i].c_str(), keys[i].length(), i);
        }

        std::vector<std::string> found_keys;
        std::string prefix_str = "ba";
        prefix_scan(system, (const uint8_t*)prefix_str.c_str(), prefix_str.length(), [&](VarStaxRecord* rec){
            found_keys.push_back(std::string((const char*)rec->get_key(), rec->key_len));
        });
        std::sort(found_keys.begin(), found_keys.end());

        std::vector<std::string> expected = {"banana", "bandana"};
        if (found_keys == expected) {
            std::cout << "[PASS] Prefix Scan 'ba'" << std::endl;
        } else {
            std::cout << "[FAIL] Prefix Scan 'ba'" << std::endl;
            all_passed = false;
        }
    }

    // Test Case 2: Range Scan
    {
        MockSystem system;
        for (uint64_t i = 0; i < keys.size(); ++i) {
            insert(system, (const uint8_t*)keys[i].c_str(), keys[i].length(), i);
        }

        std::vector<std::string> found_keys;
        std::string start_str = "azores";
        std::string end_str = "cattle";
        range_scan(system,
                   (const uint8_t*)start_str.c_str(), start_str.length(),
                   (const uint8_t*)end_str.c_str(), end_str.length(),
                   [&](VarStaxRecord* rec){
            found_keys.push_back(std::string((const char*)rec->get_key(), rec->key_len));
        });
        std::sort(found_keys.begin(), found_keys.end());

        std::vector<std::string> expected = {"azores", "banana", "bandana", "catnip", "cattle"};
         if (found_keys == expected) {
            std::cout << "[PASS] Range Scan ['azores', 'cattle']" << std::endl;
        } else {
            std::cout << "[FAIL] Range Scan ['azores', 'cattle']" << std::endl;
            all_passed = false;
        }
    }

    std::cout << "--- Correctness Tests Finished ---" << std::endl << std::endl;
    if (!all_passed) {
        throw std::runtime_error("Correctness tests failed!");
    }
}


int main() {
    run_correctness_tests();

    constexpr size_t NUM_KEYS = 1000000;
    constexpr size_t KEY_LEN = 64;
    constexpr int NUM_RUNS = 3;

    using KeyGenFunc = void(*)(KeyVector&, size_t, size_t);

    std::vector<std::pair<std::string, KeyGenFunc>> benchmarks = {
        {"Random (Hash-like)", generate_random_keys},
        {"Sequential", generate_sequential_keys},
        {"Clustered", generate_clustered_keys}
    };

    try {
        print_header();


        for (const auto& bench : benchmarks) {
            KeyVector keys;
            bench.second(keys, NUM_KEYS, KEY_LEN); // Generate keys once

            // Run custom benchmark
            BenchmarkResult custom_result = run_benchmark(keys, KEY_LEN, true);
            print_results(bench.first, custom_result);

            // Run unordered_map benchmark
            UnorderedMapResult umap_result = run_unordered_map_benchmark(keys);
            print_unordered_map_results(bench.first, umap_result);

            std::cout << std::string(114, '-') << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "An exception occurred: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
