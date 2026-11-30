#pragma once

#include <list>
#include <optional>
#include <unordered_map>
#include <vector>

namespace vs {

/// Bookkeeping for a fixed number of GPU brick slots with least-recently-used eviction.
/// It never evicts a brick that was used in the current frame: if every slot holds a brick
/// the current view needs, the cache is saturated and insert() refuses new bricks instead
/// of thrashing. Pure CPU logic, so it is unit-tested without a GPU.
class BrickCache {
public:
    explicit BrickCache(int slotCount);

    struct Insertion {
        int slot = -1;
        std::optional<int> evicted; ///< Brick that previously owned the slot, if any.
    };

    [[nodiscard]] int slotCount() const noexcept { return slotCount_; }
    [[nodiscard]] int residentCount() const noexcept { return static_cast<int>(entries_.size()); }
    [[nodiscard]] std::optional<int> slotOf(int brick) const;

    /// Marks a resident brick as used in `frame`. Does nothing for bricks that are not resident.
    void touch(int brick, long long frame);

    /// Places a brick that is not resident yet. Uses a free slot, otherwise evicts the least
    /// recently used brick. Returns nullopt if every resident brick was used in `frame`.
    [[nodiscard]] std::optional<Insertion> insert(int brick, long long frame);

    /// How many bricks insert() could still accept in `frame`: free slots plus resident bricks that
    /// were not used in `frame`.
    [[nodiscard]] int availableSlots(long long frame) const;

    /// Drops every brick; all slots become free.
    void clear();

private:
    struct Entry {
        int slot = -1;
        long long lastUsed = -1;
        std::list<int>::iterator position;
    };

    int slotCount_ = 0;
    std::list<int> lru_; ///< Front: most recently used brick.
    std::unordered_map<int, Entry> entries_;
    std::vector<int> freeSlots_;
};

} // namespace vs
