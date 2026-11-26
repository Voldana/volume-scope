#pragma once

#include "core/Volume.h"

namespace vs {

/// Density of the synthetic test volume at a point in [-1, 1]^3.
[[nodiscard]] float testVolumeValue(float px, float py, float pz) noexcept;

/// Synthetic test volume (dense core, ring, rippled outer shell) so the viewer and
/// tests work without downloading a dataset.
[[nodiscard]] Volume makeTestVolume(Dims dims = {192, 192, 192});

} // namespace vs
