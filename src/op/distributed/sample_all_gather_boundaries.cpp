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

#include "op/distributed/sample_all_gather_boundaries.hpp"

#include "cudf/cudf_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "exchange/all_gather.hpp"
#include "exchange/exchange_service.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/distributed/sort_range_sizing.hpp"
#include "op/distributed/sort_sample_weights.hpp"
#include "op/merge/gpu_merge_impl.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "sirius/exception.hpp"

#include <cudf/copying.hpp>
#include <cudf/merge.hpp>
#include <cudf/search.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <numeric>
#include <span>
#include <utility>

namespace sirius::op {

namespace {

//! Whether @p gpu charges an allocation to the reservation of the stream it is made on, not to the
//! one of the thread that makes it. A space no reservation manager knows is taken to track per
//! thread, as Sirius configures its own.
bool reserves_per_stream(cucascade::memory::memory_space const& gpu)
{
  using manager = sirius::memory::sirius_memory_reservation_manager;
  return manager::gpu_allocation_tracking_scope(gpu) ==
         manager::allocation_tracking_scope::PER_STREAM;
}

std::size_t ceil_div(std::size_t count, std::size_t divisor)
{
  return count == 0 ? 0 : 1 + (count - 1) / divisor;
}

//! Every worker's summary as one sorted table, with the input rows its rows stand for.
struct global_sample {
  cudf::table_view keys;
  //! rows_through[j]: the input rows that rows 0 to j of keys stand for.
  std::vector<std::uint64_t> rows_through;
  //! What keys points into when more than one worker sent a summary.
  std::unique_ptr<cudf::table> merged;

  //! The input rows the whole sample stands for.
  [[nodiscard]] std::uint64_t input_rows() const { return rows_through.back(); }
  //! The input rows the rows before @p row stand for; @p row may be one past the last.
  [[nodiscard]] std::uint64_t rows_before(cudf::size_type row) const
  {
    return row == 0 ? 0 : rows_through[static_cast<std::size_t>(row) - 1];
  }
  //! The input rows @p row stands for.
  [[nodiscard]] std::uint64_t stands_for(cudf::size_type row) const
  {
    return rows_through[static_cast<std::size_t>(row)] - rows_before(row);
  }
  //! The row that stands for input row @p rank: the first one the rows through it pass.
  [[nodiscard]] int32_t row_of(std::uint64_t rank) const
  {
    auto const at = std::upper_bound(rows_through.begin(), rows_through.end(), rank);
    return static_cast<int32_t>(
      std::min(static_cast<std::size_t>(at - rows_through.begin()), rows_through.size() - 1));
  }
  //! row_of() for a rank that may lie inside an input row.
  [[nodiscard]] int32_t row_at(double rank) const
  {
    auto const at = std::upper_bound(
      rows_through.begin(), rows_through.end(), rank, [](double value, std::uint64_t through) {
        return value < static_cast<double>(through);
      });
    return static_cast<int32_t>(
      std::min(static_cast<std::size_t>(at - rows_through.begin()), rows_through.size() - 1));
  }
};

/**
 * @brief Merges the workers' summaries, each sorted, into the global sample.
 *
 * @param summaries The summaries, in worker order.
 * @param stands_for The input rows each summary row stands for, one summary after another.
 */
global_sample merge_summaries(std::vector<cudf::table_view> const& summaries,
                              std::vector<std::uint64_t> const& stands_for,
                              std::vector<cudf::order> const& column_order,
                              std::vector<cudf::null_order> const& null_precedence,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref mr)
{
  global_sample out;
  // The summary row each row of the global sample is.
  std::vector<int32_t> origin(stands_for.size());
  std::iota(origin.begin(), origin.end(), 0);
  if (summaries.size() == 1) {
    out.keys = summaries.front();
  } else {
    // The merge carries the rows' numbers as one more column, so they come back in the order of
    // the merged rows. Rows equal on every key may come back in any order: what a run of them
    // stands for is the same.
    auto const column = sirius_physical_sort_sample::index_column(origin, stream, mr);
    std::vector<cudf::table_view> tables;
    tables.reserve(summaries.size());
    cudf::size_type offset = 0;
    for (auto const& keys : summaries) {
      std::vector<cudf::column_view> columns(keys.begin(), keys.end());
      columns.emplace_back(
        column->type(), keys.num_rows(), column->view().head(), nullptr, 0, offset);
      tables.emplace_back(columns);
      offset += keys.num_rows();
    }
    std::vector<cudf::size_type> key_indices(column_order.size());
    std::iota(key_indices.begin(), key_indices.end(), 0);
    out.merged = cudf::merge(tables, key_indices, column_order, null_precedence, stream, mr);
    out.keys   = out.merged->select(key_indices);
    auto const merged_origin = out.merged->get_column(out.merged->num_columns() - 1).view();
    CUDF_CUDA_TRY(cudaMemcpyAsync(origin.data(),
                                  merged_origin.data<int32_t>(),
                                  origin.size() * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  }
  out.rows_through.reserve(origin.size());
  std::uint64_t through = 0;
  for (auto const row : origin) {
    through += stands_for[static_cast<std::size_t>(row)];
    out.rows_through.push_back(through);
  }
  return out;
}

//! @p rows of @p sorted, as a table.
std::unique_ptr<cudf::table> rows_of(cudf::table_view sorted,
                                     std::vector<int32_t> const& rows,
                                     ::cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr)
{
  auto const column = sirius_physical_sort_sample::index_column(rows, stream, mr);
  return cudf::gather(sorted, column->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
}

/**
 * @brief The global sample's rows, counted in the row that stands for the most input rows.
 *
 * Cuts are spaced by input rows, so a row that stands for many of them can hold several cuts. No
 * row holds more of them than a row of a sample this size would, if all its rows stood for as many
 * input rows as the heaviest. 0 when a held summary's rows are not recorded: nothing then bounds
 * the cuts in a row.
 */
std::size_t rows_at_heaviest(std::span<exchange::input_estimate const> inputs,
                             exchange::pending_all_gather::held_tables const& held)
{
  auto const represented = represented_sort_rows(inputs, held.rows_by_worker);
  std::uint64_t all      = 0;
  std::uint64_t heaviest = 0;
  std::size_t counted    = 0;
  for (std::size_t w = 0; w < represented.size(); ++w) {
    auto const rows = held.rows_by_worker[w];
    if (rows == 0) { continue; }
    ++counted;
    all += represented[w];
    heaviest = std::max<std::uint64_t>(heaviest, ceil_div(represented[w], rows));
  }
  if (counted != held.tables || heaviest == 0) { return 0; }
  return static_cast<std::size_t>(all / heaviest);
}

//! Where a cut of the global sample falls.
struct sample_cut {
  //! Of the rows equal to the cut's key that lie in its range, the fraction below the cut.
  double fraction = 0;
  //! The cut, in input rows the sample stands for: it may lie inside the rows of one sample row.
  double rank = 0;
};

//! The input rows that the sample's rows equal to one key stand for: [first, past).
struct key_rows {
  double first = 0;
  double past  = 0;
};

/**
 * @brief Places a cut that is wanted at @p rank of the input rows the global sample stands for.
 *
 * @param rank The rank, in input rows: it lies in a sample row whose key the cut's boundary is.
 * @param run The input rows that the sample's rows equal to that key stand for.
 * @param first The start of the range the cut divides, in input rows; it may lie inside the rows
 * of one sample row.
 * @param past The end of that range.
 * @param before_key Whether the cut goes before the key: for a key the sample holds once, in a row
 * that stands for a small part of the range.
 */
sample_cut place_cut(double rank, key_rows run, double first, double past, bool before_key)
{
  // The rows equal to the key that lie in the range.
  auto const begin = std::max(run.first, first);
  auto const end   = std::min(run.past, past);
  if (!(begin < end)) {
    throw sirius::internal_exception(
      "[sort_sample] a boundary's key has no row in its range of the global sample");
  }
  // As without the split: no batch is searched for the rows equal to the key.
  if (before_key) { return {0.0, begin}; }
  // Below 1: the rank is below the range's end, and rounding must not make the fraction 1.
  auto const fraction = std::clamp((rank - begin) / (end - begin), 0.0, std::nextafter(1.0, 0.0));
  // The rank asked for, not one worked back from the fraction: rounding can put that just below
  // a whole row, and the range that ends at this cut would lose the row.
  return {fraction, std::clamp(rank, begin, end)};
}

}  // namespace

sample_all_gather_boundaries::sample_all_gather_boundaries(
  std::shared_ptr<exchange::exchange_service> service,
  exchange::stream_id stream,
  cucascade::memory::memory_space& gpu,
  std::vector<cudf::order> column_order,
  std::vector<cudf::null_order> null_precedence,
  set_exchange_boundaries_fn set_exchange_boundaries,
  std::chrono::milliseconds timeout)
  : _service(std::move(service)),
    _stream(stream),
    _gpu(&gpu),
    _column_order(std::move(column_order)),
    _null_precedence(std::move(null_precedence)),
    _set_exchange_boundaries(std::move(set_exchange_boundaries)),
    _timeout(timeout)
{
}

sample_all_gather_boundaries::~sample_all_gather_boundaries() = default;

void sample_all_gather_boundaries::on_ready(std::function<void()> wake) { _wake = std::move(wake); }

bool sample_all_gather_boundaries::ready() const
{
  std::lock_guard lock{_mutex};
  return _made || (_gather && _gather->complete());
}

bool sample_all_gather_boundaries::holds_gathered_samples() const
{
  std::lock_guard lock{_mutex};
  return _gather != nullptr;
}

void sample_all_gather_boundaries::throw_if_failed() const
{
  std::exception_ptr error;
  {
    std::lock_guard lock{_mutex};
    if (_gather) { error = _gather->error(); }
  }
  if (error) { std::rethrow_exception(error); }
}

std::size_t sample_all_gather_boundaries::make_peak_bytes() const
{
  std::lock_guard lock{_mutex};
  // A failed gather allocates nothing: make() rethrows its error.
  if (!_gather || _gather->error()) { return 0; }
  auto const held = _gather->held();
  // A summary that landed off the GPU is copied to it on the converter's stream. Where
  // reservations are tracked per stream that copy is charged outside this task's, so reserving
  // for it would take the room the copy needs.
  auto const copied = reserves_per_stream(*_gpu) ? std::size_t{0} : held.off_gpu_bytes;
  // One summary is the global sample as it stands. Several are merged into a copy of them all.
  auto merged = held.tables > 1 ? held.bytes : std::size_t{0};
  // The exchange's world - 1 boundaries are rows of the sample: all of it at most, and a row
  // more than once when it has fewer rows than that.
  auto const world      = static_cast<std::size_t>(_service->world_size());
  auto const boundaries = world - 1;
  auto repeats          = held.rows == 0 ? boundaries : (boundaries + held.rows - 1) / held.rows;
  std::size_t own       = _num_parts > 1 ? held.bytes : 0;
  if (_split_equal_keys) {
    auto const inputs = _gather->input_estimates();
    auto const parts =
      received_sort_range_count(mean_sort_input(inputs), _target_range_bytes, _num_parts);
    // The cuts are spaced by the input rows the sample stands for, so its rows count as they
    // would if each stood for as many as the heaviest.
    auto const rows = rows_at_heaviest(inputs, held);
    // The merge carries each row's number in one more INT32 column: that column and its merged
    // copy.
    if (held.tables > 1) {
      merged = memory::saturating_add(
        merged, memory::saturating_mul(held.rows, 2 * sizeof(cudf::size_type)));
    }
    // A row holds the exchange cuts that fall in the input rows it stands for.
    repeats = rows == 0 ? boundaries : std::min(boundaries, ceil_div(world, rows));
    // Cuts can repeat a sample row. A singleton exchange cut that goes before its key can
    // shorten this worker's sample interval by less than one row. Bound how many evenly spaced
    // picks can lie in that row, including a worker whose whole interval is inside it.
    auto const share  = rows / world;
    auto const width  = share > 1 ? share - 1 : 1;
    auto const copies = std::min(parts - 1, ceil_div(parts, width));
    own               = memory::saturating_mul(held.bytes, copies);
    if (copies > 1) {
      // Index and both search positions for every internal boundary.
      own = memory::saturating_add(own, (parts - 1) * 3 * sizeof(cudf::size_type));
    }
  }
  auto const exchange = memory::saturating_mul(held.bytes, repeats);
  return memory::saturating_add(memory::saturating_add(copied, merged),
                                memory::saturating_add(exchange, own));
}

void sample_all_gather_boundaries::share(request const& request, ::cuda::stream_ref stream)
{
  auto const& sample_keys = request.sample_keys;
  auto const sample_bytes = request.sample_bytes;
  auto num_parts          = request.num_parts;
  // The planner's cardinality is cluster-wide. Scale it before using it to
  // decide how many sample keys this sender contributes.
  //
  // Only a sort that splits equal keys is corrected, here and in weighted_boundaries_from(),
  // because the planner gives this hook no other sort. wrap_order_by() plans every ORDER BY with
  // split_equal_keys::yes. The one sort planned with split_equal_keys::no is the input of a
  // framed window (build_window_sort_exchange()). distribute_plan() refuses its WINDOW parent
  // before it reaches the sort below, and would refuse the sort as well: its ranges are cut on
  // the partition keys, a prefix of its sort keys. A distributed window needs these corrections
  // for its sort before distribute_plan() places it.
  if (request.split_equal_keys && request.input.planner.rows > 0) {
    auto const world = _service->world_size();
    num_parts        = choose_sort_range_count(
      std::max<std::size_t>(request.input.local.bytes,
                            ceil_div(request.input.planner.bytes, world)),
      std::max<std::size_t>(request.input.local.rows, ceil_div(request.input.planner.rows, world)),
      request.target_range_bytes,
      sample_keys.num_rows());
  }
  auto& gpu     = *_gpu;
  auto const mr = gpu.get_default_allocator();
  {
    std::lock_guard lock{_mutex};
    // A retry of a task whose summary went out.
    if (_gather || _made) { return; }
    // The peers may hold part of what a failed send left: another would not match it.
    if (_share_entered) {
      throw sirius::internal_exception("[sort_sample] the boundary all-gather cannot run again");
    }
  }

  // This worker's summary: evenly spaced rows of its sample, enough to give each of num_parts
  // partitions summary_rows_per_partition rows of the global sample in this worker's range. Fewer
  // when the sample fell short of sort_sample_bytes, so a worker with little input has little say
  // in where the ranges fall. Not the local sample alone: it describes the rows this worker sends,
  // not the ones it receives.
  std::shared_ptr<::cucascade::data_batch> summary;
  if (auto const rows = sample_keys.num_rows(); rows > 0) {
    auto const full = std::max(distributed_summary_rows, summary_rows_per_partition * num_parts);
    auto const say  = request.target_sample_bytes == 0
                        ? 1.0
                        : std::min(1.0,
                                  static_cast<double>(sample_bytes) /
                                    static_cast<double>(request.target_sample_bytes));
    auto const take = std::clamp<std::size_t>(
      static_cast<std::size_t>(say * static_cast<double>(full)), 1, static_cast<std::size_t>(rows));
    std::vector<int32_t> indices(take);
    for (std::size_t i = 0; i < take; ++i) {
      indices[i] = static_cast<int32_t>(i * static_cast<std::size_t>(rows) / take);
    }
    auto const column = sirius_physical_sort_sample::index_column(indices, stream, mr);
    summary           = make_data_batch(
      cudf::gather(sample_keys, column->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream, mr),
      gpu,
      stream,
      request.telemetry);
  }
  // The task that makes the boundaries reads this summary on another stream, and the caller
  // frees the key rows it was taken from: it is written before either.
  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));

  {
    std::lock_guard lock{_mutex};
    _num_parts          = num_parts;
    _split_equal_keys   = request.split_equal_keys;
    _target_range_bytes = request.target_range_bytes;
    _telemetry          = request.telemetry;
    _share_entered      = true;
  }
  // Not under _mutex: summaries that are already here complete the gather while it is made, and
  // _wake may ask ready(). The caller looks at ready() again once this has returned.
  auto gather = std::make_unique<exchange::pending_all_gather>(
    *_service,
    _stream,
    std::move(summary),
    _wake,
    _timeout,
    request.split_equal_keys ? request.input : exchange::input_estimate{});
  std::lock_guard lock{_mutex};
  _gather = std::move(gather);
}

sort_boundaries sample_all_gather_boundaries::make(::cuda::stream_ref stream)
{
  exchange::pending_all_gather const* gather = nullptr;
  {
    std::lock_guard lock{_mutex};
    // The peers are past this gather: its summaries were released with the boundaries.
    if (_made) {
      throw sirius::internal_exception("[sort_sample] the boundary all-gather cannot run again");
    }
    gather = _gather.get();
  }
  if (gather == nullptr) {
    throw sirius::internal_exception(
      "[sort_sample] boundaries asked for before this worker shared its sample");
  }
  // Every worker's summary, merged in worker order: the same global sample on every worker. Only
  // this task resets _gather, so it outlives the lock.
  auto const gathered = gather->tables(*_gpu, stream.get());
  sort_boundaries made;
  try {
    made = _split_equal_keys ? weighted_boundaries_from(gathered, gather->input_estimates(), stream)
                             : boundaries_from(gathered, _telemetry, stream);
    // The boundaries may be copied straight from a gathered batch: that read ends before the
    // batch is freed.
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  } catch (...) {
    // A summary copied here from host is owned by `gathered` alone and freed on the stream that
    // copied it, so what this task still reads of it on `stream` must end before it unwinds. The
    // failure on its way out is the one to report. The status of this wait is left for the
    // task's own handler, which waits on the stream again and classifies what it finds.
    static_cast<void>(cudaStreamSynchronize(stream.get()));
    throw;
  }
  std::unique_ptr<exchange::pending_all_gather> released;
  {
    std::lock_guard lock{_mutex};
    released = std::move(_gather);
    _made    = true;
  }
  return made;
}

sort_boundaries sample_all_gather_boundaries::boundaries_from(
  std::vector<std::shared_ptr<::cucascade::data_batch>> const& gathered,
  telemetry::batch_telemetry_info const& telemetry,
  ::cuda::stream_ref stream)
{
  auto const& column_order    = _column_order;
  auto const& null_precedence = _null_precedence;
  auto& gpu                   = *_gpu;
  auto const mr               = gpu.get_default_allocator();
  auto const world            = _service->world_size();
  auto const worker           = _service->worker();

  std::vector<::cucascade::read_only_data_batch> parts;
  for (auto const& g : gathered) {
    if (g) { parts.push_back(g->to_read_only()); }
  }
  if (parts.empty()) { return {}; }
  std::vector<int> keys(column_order.size());
  std::iota(keys.begin(), keys.end(), 0);
  std::shared_ptr<::cucascade::data_batch> merged;
  if (parts.size() > 1) {
    merged = gpu_merge_impl::merge_order_by(
      parts, keys, column_order, null_precedence, stream, gpu, telemetry);
  }
  auto const global =
    merged ? get_cudf_table_view(merged->to_read_only()) : get_cudf_table_view(parts.front());
  auto const total = global.num_rows();

  // The range exchange's world - 1 boundaries, evenly spaced over the global sample.
  cudf::size_type lo = 0;
  cudf::size_type hi = total;
  if (world > 1) {
    std::shared_ptr<cudf::table const> exchange_boundaries =
      sirius_physical_sort_sample::evenly_spaced(global, 0, total, world, stream, mr);
    // This worker's range of the global sample: from the first row not below its lower boundary
    // to the first not below its upper one, as the exchange routes rows.
    std::vector<cudf::size_type> at(world - 1);
    auto const starts = cudf::lower_bound(
      global, exchange_boundaries->view(), column_order, null_precedence, stream, mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(at.data(),
                                  starts->view().data<cudf::size_type>(),
                                  at.size() * sizeof(cudf::size_type),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    if (worker > 0) { lo = at[worker - 1]; }
    if (worker + 1 < world) { hi = at[worker]; }
    _set_exchange_boundaries(std::move(exchange_boundaries), {});
  }

  // This worker's partition boundaries, from the part of the global sample inside its range.
  auto const parts_here = std::min<std::size_t>(_num_parts, std::max<cudf::size_type>(1, hi - lo));
  if (parts_here <= 1) { return {}; }
  return {parts_here,
          sirius_physical_sort_sample::evenly_spaced(global, lo, hi - lo, parts_here, stream, mr),
          {}};
}

sort_boundaries sample_all_gather_boundaries::weighted_boundaries_from(
  std::vector<std::shared_ptr<::cucascade::data_batch>> const& gathered,
  std::span<exchange::input_estimate const> inputs,
  ::cuda::stream_ref stream)
{
  auto const& column_order    = _column_order;
  auto const& null_precedence = _null_precedence;
  auto const mr               = _gpu->get_default_allocator();
  auto const world            = static_cast<std::size_t>(_service->world_size());
  auto const worker           = static_cast<std::size_t>(_service->worker());

  // The input rows each row of each summary stands for: see represented_sort_rows().
  std::vector<::cucascade::read_only_data_batch> parts;
  std::vector<std::size_t> summary_rows(gathered.size(), 0);
  for (std::size_t w = 0; w < gathered.size(); ++w) {
    if (!gathered[w]) { continue; }
    parts.push_back(gathered[w]->to_read_only());
    summary_rows[w] = static_cast<std::size_t>(get_cudf_table_view(parts.back()).num_rows());
  }
  std::vector<cudf::table_view> summaries;
  summaries.reserve(parts.size());
  for (auto const& part : parts) {
    summaries.push_back(get_cudf_table_view(part));
  }
  auto const represented = represented_sort_rows(inputs, summary_rows);
  std::vector<std::uint64_t> stands_for;
  for (std::size_t w = 0; w < summary_rows.size(); ++w) {
    append_summary_row_weights(stands_for, represented[w], summary_rows[w]);
  }
  if (stands_for.empty()) { return {}; }
  auto const sample =
    merge_summaries(summaries, stands_for, column_order, null_precedence, stream, mr);
  auto const global = sample.keys;
  auto const all    = sample.input_rows();
  // The input rows that the sample's rows equal to one key stand for.
  auto const rows_of_key = [&sample](sirius_physical_sort_sample::equal_key_run run) {
    return key_rows{static_cast<double>(sample.rows_before(run.first)),
                    static_cast<double>(sample.rows_before(run.past))};
  };

  // This worker's range of the input rows the sample stands for: either end may lie inside the
  // rows of one sample row.
  double first = 0;
  auto past    = static_cast<double>(all);
  if (world > 1) {
    // The exchange cuts at i / world of the input rows the sample stands for, which may lie
    // inside the rows equal to the boundary and inside those of one sample row. With fewer sample
    // rows than workers several boundaries are one row, and their ranks tell them apart. Each
    // worker's range is then its equal share of the input rows.
    std::vector<double> ranks(world - 1);
    std::vector<int32_t> picked(world - 1);
    for (std::size_t i = 1; i < world; ++i) {
      // i * all / world: the input row it lies in, and how far into that row.
      auto const at    = static_cast<__uint128_t>(all) * i;
      auto const whole = static_cast<std::uint64_t>(at / world);
      ranks[i - 1] =
        static_cast<double>(whole) +
        static_cast<double>(static_cast<std::uint64_t>(at % world)) / static_cast<double>(world);
      picked[i - 1] = sample.row_of(whole);
    }
    std::shared_ptr<cudf::table const> exchange_boundaries = rows_of(global, picked, stream, mr);
    auto const runs = sirius_physical_sort_sample::equal_key_runs(
      global, exchange_boundaries->view(), column_order, null_precedence, stream, mr);
    std::vector<double> exchange_fractions(world - 1);
    std::vector<double> cuts(world - 1);
    for (std::size_t i = 1; i < world; ++i) {
      auto const run = runs[i - 1];
      // A key the sample holds once, in a row that stands for at most 1 / fine_rows_per_range of
      // a worker's share: the cut goes before the key.
      bool const before_key =
        run.past - run.first == 1 &&
        static_cast<__uint128_t>(sample.stands_for(run.first)) * fine_rows_per_range * world <= all;
      auto const cut =
        place_cut(ranks[i - 1], rows_of_key(run), 0.0, static_cast<double>(all), before_key);
      exchange_fractions[i - 1] = cut.fraction;
      cuts[i - 1]               = cut.rank;
    }
    if (worker > 0) { first = cuts[worker - 1]; }
    if (worker + 1 < world) { past = cuts[worker]; }
    _set_exchange_boundaries(std::move(exchange_boundaries), std::move(exchange_fractions));
  }

  // This worker's partition boundaries, from the part of the global sample inside its range.
  auto const parts_here =
    received_sort_range_count(mean_sort_input(inputs), _target_range_bytes, _num_parts);
  if (parts_here <= 1) { return {}; }
  // The range may start and end inside the rows a sample row stands for, of which only that part
  // is sent here. So the boundaries are evenly spaced by input rows between the range's two ends,
  // and each one's fraction counts the rows equal to it inside the range.
  std::vector<double> ranks(parts_here - 1);
  std::vector<int32_t> picked(parts_here - 1);
  for (std::size_t j = 1; j < parts_here; ++j) {
    // Below the range's end, whatever the rounding: the cut then lies in a row of the range.
    ranks[j - 1] =
      std::min(first + (past - first) * static_cast<double>(j) / static_cast<double>(parts_here),
               std::nextafter(past, first));
    picked[j - 1] = sample.row_at(ranks[j - 1]);
  }
  auto boundaries = rows_of(global, picked, stream, mr);
  auto const runs = sirius_physical_sort_sample::equal_key_runs(
    global, boundaries->view(), column_order, null_precedence, stream, mr);
  std::vector<double> fractions(parts_here - 1);
  for (std::size_t j = 1; j < parts_here; ++j) {
    auto const run = runs[j - 1];
    // As for the exchange's cuts, with a part of this worker's range in place of a worker's share.
    bool const before_key =
      run.past - run.first == 1 && static_cast<double>(sample.stands_for(run.first)) *
                                       static_cast<double>(fine_rows_per_range * parts_here) <=
                                     past - first;
    fractions[j - 1] = place_cut(ranks[j - 1], rows_of_key(run), first, past, before_key).fraction;
  }
  return {parts_here, std::move(boundaries), std::move(fractions)};
}

}  // namespace sirius::op
