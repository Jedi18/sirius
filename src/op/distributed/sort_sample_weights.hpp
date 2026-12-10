/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "exchange/messages.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace sirius::op {

//! The most input rows the summaries of a distributed sort stand for together. Every count up to
//! it is a whole number a double holds, so a cut placed in doubles lies in the row it was meant
//! for.
inline constexpr std::uint64_t max_represented_sort_rows = std::uint64_t{1} << 53;

/**
 * @brief The input rows each worker's summary stands for in the global sample of a distributed
 * sort.
 *
 * Two workers can send summaries of as many rows when one read a hundred times the input. The
 * global sample's rows are therefore counted by the input rows they stand for, not one each.
 *
 * - A worker that sent no summary stands for nothing: the sample has no key of its own to cut at.
 *   That is a worker with no input.
 * - A worker that sent one stands for the rows of its input: `local.rows`, measured when the input
 *   had ended and projected when a runtime estimate was at hand. Never fewer than its summary's
 *   rows, each of which is a row it read.
 * - A worker whose estimate is partial also stands for a share of the rows no worker has counted.
 *   Its input had not ended and it had no runtime estimate, so `local.rows` is only what it had
 *   read, and `planner.rows` carries the planner's count for the whole query. The rows the
 *   planner expects beyond every worker's `local.rows` are shared equally among the partial
 *   workers that sent a summary. A planner count below what the workers counted adds nothing.
 *
 * The counts add up to no more than max_represented_sort_rows: a worker's is cut to its equal
 * part of that.
 *
 * @param inputs Each worker's input estimate, in worker order.
 * @param summary_rows The rows of each worker's summary, in worker order; 0 for none.
 */
[[nodiscard]] inline std::vector<std::uint64_t> represented_sort_rows(
  std::span<exchange::input_estimate const> inputs, std::span<std::size_t const> summary_rows)
{
  auto const world = summary_rows.size();
  std::vector<std::uint64_t> rows(world, 0);
  // Each estimate fits uint64_t, but their sum can exceed it.
  __uint128_t counted   = 0;
  std::uint64_t planner = 0;
  std::size_t partial   = 0;
  for (std::size_t w = 0; w < world; ++w) {
    auto const input = w < inputs.size() ? inputs[w] : exchange::input_estimate{};
    auto const own   = std::max<std::uint64_t>(input.local.rows, summary_rows[w]);
    counted += own;
    planner = std::max(planner, input.planner.rows);
    if (summary_rows[w] == 0) { continue; }
    rows[w] = own;
    if (input.planner.rows > 0) { ++partial; }
  }
  auto const uncounted = planner > counted ? planner - static_cast<std::uint64_t>(counted) : 0;
  auto const most      = max_represented_sort_rows / std::max<std::size_t>(world, 1);
  for (std::size_t w = 0; w < world; ++w) {
    if (rows[w] == 0) { continue; }
    if (w < inputs.size() && inputs[w].planner.rows > 0) {
      // Below `most` first, so the sum cannot pass 64 bits.
      rows[w] = std::min(rows[w], most) + std::min<std::uint64_t>(uncounted / partial, most);
    }
    // Never fewer than the summary's rows, which are far below `most`.
    rows[w] = std::max<std::uint64_t>(std::min(rows[w], most), summary_rows[w]);
  }
  return rows;
}

/**
 * @brief Appends the input rows each row of one summary stands for.
 *
 * The @p rows a summary stands for are shared out over its @p summary_rows rows, which are evenly
 * spaced in its worker's sample. They add up to @p rows, and differ by at most one.
 */
inline void append_summary_row_weights(std::vector<std::uint64_t>& stands_for,
                                       std::uint64_t rows,
                                       std::size_t summary_rows)
{
  // k * rows / summary_rows, without a product past 64 bits.
  auto const through = [rows, summary_rows](std::size_t k) {
    return static_cast<std::uint64_t>(static_cast<__uint128_t>(rows) * k / summary_rows);
  };
  for (std::size_t k = 0; k < summary_rows; ++k) {
    stands_for.push_back(through(k + 1) - through(k));
  }
}

}  // namespace sirius::op
