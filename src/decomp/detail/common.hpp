#pragma once

#include <lazuli/core/error.hpp>

#include <cstddef>
#include <string>
#include <utility>

namespace lazuli::detail::decomp::impl {

/// Panel width shared by the factorisations.
inline constexpr std::size_t panel_width = 64;

[[nodiscard]] inline error make_error(error_code code, std::string message) {
    return error{code, std::move(message)};
}

}  // namespace lazuli::detail::decomp::impl
