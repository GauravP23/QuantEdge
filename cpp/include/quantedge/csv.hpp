#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "quantedge/types.hpp"

namespace quantedge {

/// Load an OHLCV-style market event CSV. The ``label`` column is optional.
std::vector<Event> load_events(const std::string& path, std::size_t limit = 0);

/// Escape a string for inclusion in a JSON document.
std::string json_escape(const std::string& value);

}  // namespace quantedge
