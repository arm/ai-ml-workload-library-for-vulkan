/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mlworkloadlib/result.hpp"

#include <gtest/gtest.h>

#include <type_traits>
#include <utility>

namespace {

using namespace mlsdk::workloadlib;

// Model an object whose address must remain stable once callers can borrow it.
class Stable {
  public:
    explicit Stable(int value) : value_(value) {}
    int value() const { return value_; }

  private:
    Stable(Stable &&) = default;
    int value_;

    friend class Result<Stable>;
};

static_assert(!std::is_copy_constructible_v<Result<Stable>>);
static_assert(!std::is_move_constructible_v<Result<Stable>>);

TEST(ResultTest, ReportsFailureWithoutConstructingAValue) {
    const auto result = Result<Stable>::failure(Status::InvalidArgument);
    EXPECT_FALSE(result);
    EXPECT_EQ(result.status(), Status::InvalidArgument);
}

TEST(ResultTest, BorrowsTheValueInPlace) {
    auto result = Result<int>::fromFactory([] { return 42; });
    ASSERT_TRUE(result);
    EXPECT_EQ(result.status(), Status::Success);
    *result = 7;
    EXPECT_EQ(*std::as_const(result), 7);
}

TEST(ResultTest, TransfersOwnershipOnce) {
    auto result = Result<Stable>::fromFactory([] { return Stable(42); });
    ASSERT_TRUE(result);
    EXPECT_EQ(result->value(), 42);
    const auto owner = std::move(result).take();
    EXPECT_EQ(owner.value(), 42);
    // take() explicitly guarantees a queryable failure state.
    // NOLINTNEXTLINE(bugprone-use-after-move)
    EXPECT_FALSE(result);
    EXPECT_EQ(result.status(), Status::InvalidState);
}

} // namespace
