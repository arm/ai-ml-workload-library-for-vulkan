/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "mlworkloadlib/status.hpp"

#include <gtest/gtest.h>

#define ASSERT_SUCCESS(expression) ASSERT_EQ((expression), ::mlsdk::workloadlib::Status::Success)
