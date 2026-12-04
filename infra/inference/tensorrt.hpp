#pragma once
// Shared TensorRT timing cache path: tactic timings depend on the GPU, not the model.
#include <cstdlib>
#include <filesystem>
#include <string>

namespace stsrl::infra::detail {
inline std::string timing_cache() {
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    const char* home = std::getenv("HOME");
    const auto root = xdg && *xdg ? std::filesystem::path{xdg} : std::filesystem::path{home ? home : "."} / ".cache";
    const auto path = root / "stsrl" / "tensorrt-timing";
    std::filesystem::create_directories(path);
    return path.string();
}
}  // namespace stsrl::infra::detail
