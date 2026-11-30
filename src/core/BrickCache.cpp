#include "core/BrickCache.h"

#include <stdexcept>

namespace vs {

BrickCache::BrickCache(int slotCount) : slotCount_(slotCount) {
    if (slotCount <= 0) {
        throw std::invalid_argument("BrickCache needs at least one slot");
    }
    clear();
}

std::optional<int> BrickCache::slotOf(int brick) const {
    const auto it = entries_.find(brick);
    if (it == entries_.end()) {
        return std::nullopt;
    }
    return it->second.slot;
}

void BrickCache::touch(int brick, long long frame) {
    const auto it = entries_.find(brick);
    if (it == entries_.end()) {
        return;
    }
    it->second.lastUsed = frame;
    lru_.splice(lru_.begin(), lru_, it->second.position); // Move to front; iterators stay valid.
}

std::optional<BrickCache::Insertion> BrickCache::insert(int brick, long long frame) {
    if (entries_.contains(brick)) {
        throw std::logic_error("BrickCache::insert: brick is already resident");
    }

    Insertion result;
    if (!freeSlots_.empty()) {
        result.slot = freeSlots_.back();
        freeSlots_.pop_back();
    } else {
        const int victim = lru_.back();
        const Entry& entry = entries_.at(victim);
        if (entry.lastUsed >= frame) {
            return std::nullopt; // Everything resident is in use right now.
        }
        result.slot = entry.slot;
        result.evicted = victim;
        lru_.pop_back();
        entries_.erase(victim);
    }

    lru_.push_front(brick);
    entries_[brick] = Entry{result.slot, frame, lru_.begin()};
    return result;
}

int BrickCache::availableSlots(long long frame) const {
    int available = static_cast<int>(freeSlots_.size());
    // The list is ordered by recency, so bricks used in `frame` sit at the front: count from the back.
    for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
        if (entries_.at(*it).lastUsed >= frame) {
            break;
        }
        ++available;
    }
    return available;
}

void BrickCache::clear() {
    lru_.clear();
    entries_.clear();
    freeSlots_.clear();
    // Hand out low slot numbers first.
    for (int slot = slotCount_ - 1; slot >= 0; --slot) {
        freeSlots_.push_back(slot);
    }
}

} // namespace vs
