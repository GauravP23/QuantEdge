#pragma once
#include <string_view>

enum class AddResult {
    Ok,
    DuplicateId,     // an open order already uses this ID
    ZeroQuantity,    // quantity must be greater than zero
    InvalidPrice,    // limit price must be zero or greater
};

// Filled orders leave the book immediately, so a cancel or modify of a filled
// order returns NotFound.
enum class CancelResult {
    Ok,
    NotFound,
};

enum class ModifyResult {
    Ok,
    NotFound,
};

constexpr std::string_view to_string(AddResult r) noexcept {
    switch (r) {
        case AddResult::Ok:           return "Ok";
        case AddResult::DuplicateId:  return "DuplicateId";
        case AddResult::ZeroQuantity: return "ZeroQuantity";
        case AddResult::InvalidPrice: return "InvalidPrice";
    }
    return "Unknown";
}

constexpr std::string_view to_string(CancelResult r) noexcept {
    switch (r) {
        case CancelResult::Ok:       return "Ok";
        case CancelResult::NotFound: return "NotFound";
    }
    return "Unknown";
}

constexpr std::string_view to_string(ModifyResult r) noexcept {
    switch (r) {
        case ModifyResult::Ok:       return "Ok";
        case ModifyResult::NotFound: return "NotFound";
    }
    return "Unknown";
}
