/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "mlworkloadlib/status.hpp"

#include <cassert>
#include <memory>
#include <type_traits>
#include <utility>
#include <variant>

namespace mlsdk::workloadlib {

namespace detail {

// Keep construction outside Result's friendship so the wrapper inherits T's
// public copy and move restrictions. C++17 constructs the value in place.
template <typename T> struct ResultValue {
    template <typename Factory>
    explicit ResultValue(std::in_place_t, Factory &&factory) : value(std::forward<Factory>(factory)()) {}
    T value;
};

} // namespace detail

/**
 * @brief Owns either a value of type `T` or a failure status.
 *
 * Inspired by C++23 `std::expected`, this type uses Status for all errors.
 * Check a named result with `if (result)` before accessing its value.
 * On failure, `result.status()` identifies the error.
 *
 * Borrow the value with `*result` or `result->member`. Keep the result alive
 * and at a stable address while using references or views into the value.
 *
 * To own the value directly, call `std::move(result).take()` before creating
 * views or dependent objects. This transfers ownership even when `T` grants
 * move access only to `Result<T>`. The consumed result reports
 * `Status::InvalidState` and can no longer be dereferenced.
 */
template <typename T> class [[nodiscard]] Result {
  public:
    /** @brief For API implementers, invoke a factory once to construct T in place without moving it. */
    template <typename Factory> static Result fromFactory(Factory &&factory) {
        static_assert(std::is_same_v<std::invoke_result_t<Factory>, T>, "The factory must return T by value");
        return Result(std::in_place, std::forward<Factory>(factory));
    }

    /** @brief Construct a failed result from a non-success status. */
    static Result failure(Status status) {
        assert(status != Status::Success);
        return Result(status == Status::Success ? Status::InternalError : status);
    }

    /** @brief True when the result contains a value. */
    explicit operator bool() const noexcept { return std::holds_alternative<Value>(storage_); }

    /** @brief Return Success for a value or the reported failure. */
    Status status() const noexcept {
        if (const auto *error = std::get_if<Status>(&storage_)) {
            return *error;
        }
        return storage_.valueless_by_exception() ? Status::InternalError : Status::Success;
    }

    /**
     * @brief Transfer a successful value to its final owner before borrowing it.
     *
     * No views or references to the contained object may be in use. The
     * consumed result reports InvalidState and cannot be dereferenced again.
     */
    [[nodiscard]] T take() && {
        T value(std::move(**this));
        storage_.template emplace<Status>(Status::InvalidState);
        return value;
    }

    /** @brief Access the value. Requires a successful result. */
    T &operator*() & noexcept {
        assert(*this);
        return std::get_if<Value>(&storage_)->value;
    }
    const T &operator*() const & noexcept {
        assert(*this);
        return std::get_if<Value>(&storage_)->value;
    }
    T &&operator*() && = delete;
    const T &&operator*() const && = delete;

    T *operator->() & noexcept { return std::addressof(**this); }
    const T *operator->() const & noexcept { return std::addressof(**this); }
    T *operator->() && = delete;
    const T *operator->() const && = delete;

  private:
    using Value = detail::ResultValue<T>;

    explicit Result(Status status) : storage_(status) {}
    template <typename Factory>
    Result(std::in_place_t, Factory &&factory)
        : storage_(std::in_place_type<Value>, std::in_place, std::forward<Factory>(factory)) {}

    std::variant<Status, Value> storage_;
};

} // namespace mlsdk::workloadlib
