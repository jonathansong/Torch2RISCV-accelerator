// sa HAL driver: the device (docs/iree_compiler_plan.md §5, C4). A copy of
// IREE's local-sync device (hal/drivers/local_sync/sync_device.c, same
// license, renamed) whose command buffers are sa command buffers
// (sa_command_buffer.c): the dispatches of a command buffer run as one
// descriptor list. Original notice:
//
// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "sa_device.h"

#include <stdio.h>
#include <stdlib.h>

#include "sa_context.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/internal/arena.h"
#include "iree/base/internal/cpu.h"
#include "iree/hal/drivers/local_sync/sync_event.h"
#include "iree/hal/drivers/local_sync/sync_semaphore.h"
#include "iree/hal/local/executable_environment.h"
#include "sa_command_buffer.h"
#include "iree/hal/local/local_executable_cache.h"
#include "iree/hal/utils/deferred_command_buffer.h"
#include "iree/hal/utils/file_registry.h"
#include "iree/hal/utils/queue_emulation.h"

typedef struct sa_device_t {
  iree_hal_resource_t resource;
  iree_string_view_t identifier;

  iree_allocator_t host_allocator;
  iree_hal_allocator_t* device_allocator;

  // Optional provider used for creating/configuring collective channels.
  iree_hal_channel_provider_t* channel_provider;

  iree_hal_device_topology_info_t topology_info;

  // Block pool used for command buffers with a larger block size (as command
  // buffers can contain inlined data uploads).
  iree_arena_block_pool_t large_block_pool;

  // Proactor pool (retained: its threads outlive the semaphores) and the
  // proactor the semaphores are created on (borrowed from the pool).
  iree_async_proactor_pool_t* proactor_pool;
  iree_async_proactor_t* proactor;

  // Frontier tracker of the device group (retained once assigned), this
  // device's queue axis and its epoch: the queue is synchronous, the epoch
  // advances after each signal.
  iree_async_frontier_tracker_t* frontier_tracker;
  iree_async_axis_t axis;
  iree_atomic_int64_t epoch;

  iree_host_size_t loader_count;
  iree_hal_executable_loader_t* loaders[];
} sa_device_t;

static const iree_hal_device_vtable_t sa_device_vtable;

static sa_device_t* sa_device_cast(
    iree_hal_device_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &sa_device_vtable);
  return (sa_device_t*)base_value;
}

static void sa_device_advance_frontier(sa_device_t* device) {
  if (!device->frontier_tracker) return;
  uint64_t epoch = (uint64_t)iree_atomic_fetch_add(&device->epoch, 1, iree_memory_order_acq_rel) + 1;
  iree_async_frontier_tracker_advance(device->frontier_tracker, device->axis, epoch);
}

// A queue operation: wait for |wait_semaphore_list|, run, then signal
// |signal_semaphore_list| (or fail it with the operation's error).
static iree_status_t sa_device_queue_op_begin(const iree_hal_semaphore_list_t wait_semaphore_list) {
  return iree_hal_semaphore_list_wait(wait_semaphore_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE);
}

static iree_status_t sa_device_queue_op_end(sa_device_t* device, const iree_hal_semaphore_list_t signal_semaphore_list,
                                            iree_status_t status) {
  if (iree_status_is_ok(status)) status = iree_hal_semaphore_list_signal(signal_semaphore_list, /*frontier=*/NULL);
  if (iree_status_is_ok(status)) {
    sa_device_advance_frontier(device);
  } else {
    iree_hal_semaphore_list_fail(signal_semaphore_list, iree_status_clone(status));
    if (device->frontier_tracker)
      iree_async_frontier_tracker_fail_axis(device->frontier_tracker, device->axis,
                                            iree_status_from_code(iree_status_code(status)));
  }
  return status;
}

void sa_device_params_initialize(
    sa_device_params_t* out_params) {
  memset(out_params, 0, sizeof(*out_params));
  out_params->arena_block_size = 32 * 1024;
}

static iree_status_t sa_device_check_params(
    const sa_device_params_t* params) {
  if (params->arena_block_size < 4096) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "arena block size too small (< 4096 bytes)");
  }
  return iree_ok_status();
}

iree_status_t sa_device_create(
    iree_string_view_t identifier, const sa_device_params_t* params,
    const iree_hal_device_create_params_t* create_params,
    iree_host_size_t loader_count, iree_hal_executable_loader_t** loaders,
    iree_hal_allocator_t* device_allocator, iree_allocator_t host_allocator,
    iree_hal_device_t** out_device) {
  IREE_ASSERT_ARGUMENT(params);
  IREE_ASSERT_ARGUMENT(create_params);
  IREE_ASSERT_ARGUMENT(create_params->proactor_pool);
  IREE_ASSERT_ARGUMENT(!loader_count || loaders);
  IREE_ASSERT_ARGUMENT(device_allocator);
  IREE_ASSERT_ARGUMENT(out_device);
  *out_device = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0,
                                    sa_device_check_params(params));

  sa_device_t* device = NULL;
  iree_host_size_t total_size = 0;
  iree_host_size_t identifier_offset = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, IREE_STRUCT_LAYOUT(
              sizeof(*device), &total_size,
              IREE_STRUCT_FIELD_ALIGNED(loader_count,
                                        iree_hal_executable_loader_t*, 1, NULL),
              IREE_STRUCT_FIELD_ALIGNED(identifier.size, char, 1,
                                        &identifier_offset)));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc_aligned(host_allocator, total_size,
                                        iree_alignof(sa_device_t), 0,
                                        (void**)&device));
  memset(device, 0, total_size);
  iree_hal_resource_initialize(&sa_device_vtable, &device->resource);
  iree_string_view_append_to_buffer(identifier, &device->identifier,
                                    (char*)device + identifier_offset);
  device->host_allocator = host_allocator;
  device->device_allocator = device_allocator;
  iree_hal_allocator_retain(device_allocator);
  iree_arena_block_pool_initialize(params->arena_block_size, host_allocator,
                                   &device->large_block_pool);

  device->loader_count = loader_count;
  for (iree_host_size_t i = 0; i < device->loader_count; ++i) {
    device->loaders[i] = loaders[i];
    iree_hal_executable_loader_retain(device->loaders[i]);
  }

  device->proactor_pool = create_params->proactor_pool;
  iree_async_proactor_pool_retain(device->proactor_pool);
  iree_atomic_store(&device->epoch, 0, iree_memory_order_relaxed);
  iree_status_t status = iree_async_proactor_pool_get(device->proactor_pool, 0, &device->proactor);

  if (iree_status_is_ok(status)) {
    *out_device = (iree_hal_device_t*)device;
  } else {
    iree_hal_device_release((iree_hal_device_t*)device);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void sa_device_clear_topology_info(sa_device_t* device) {
  if (device->frontier_tracker) {
    iree_async_frontier_tracker_retire_axis(device->frontier_tracker, device->axis,
                                            iree_status_from_code(IREE_STATUS_CANCELLED));
    iree_async_frontier_tracker_release(device->frontier_tracker);
    device->frontier_tracker = NULL;
    device->axis = 0;
  }
  memset(&device->topology_info, 0, sizeof(device->topology_info));
}

static void sa_device_destroy(iree_hal_device_t* base_device) {
  sa_device_t* device = sa_device_cast(base_device);
  iree_allocator_t host_allocator = iree_hal_device_host_allocator(base_device);
  IREE_TRACE_ZONE_BEGIN(z0);

  // SA_STATS: the split between the accelerator and the host fallback
  sa_context_t* context = NULL;
  if (getenv("SA_STATS") && iree_status_is_ok(sa_context_get(&context))) {
    fprintf(stderr, "sa: %llu descriptor lists on the accelerator, %llu dispatches on the host",
            (unsigned long long)context->lists, (unsigned long long)context->host_dispatches);
    if (context->rv_calls)   // plan A (SA_RV): dispatches run as generated RISC-V code
      fprintf(stderr, ", %llu dispatches as RISC-V code", (unsigned long long)context->rv_calls);
    if (context->transport && context->transport->lmem)   // (the executables' code placed, sa_loader.c)
      fprintf(stderr, "; local memory: %u exports' code, %u of %u bytes (%u exports in DDR only)",
              context->transport->lmem_exports, context->transport->lmem_used, context->transport->lmem_size,
              context->transport->ddr_exports);
    fprintf(stderr, "\n");
  }

  for (iree_host_size_t i = 0; i < device->loader_count; ++i) {
    iree_hal_executable_loader_release(device->loaders[i]);
  }

  sa_device_clear_topology_info(device);
  iree_hal_allocator_release(device->device_allocator);
  iree_hal_channel_provider_release(device->channel_provider);
  iree_async_proactor_pool_release(device->proactor_pool);

  iree_arena_block_pool_deinitialize(&device->large_block_pool);

  iree_allocator_free_aligned(host_allocator, device);

  IREE_TRACE_ZONE_END(z0);
}

static iree_string_view_t sa_device_id(
    iree_hal_device_t* base_device) {
  sa_device_t* device = sa_device_cast(base_device);
  return device->identifier;
}

static iree_allocator_t sa_device_host_allocator(
    iree_hal_device_t* base_device) {
  sa_device_t* device = sa_device_cast(base_device);
  return device->host_allocator;
}

static iree_hal_allocator_t* sa_device_allocator(
    iree_hal_device_t* base_device) {
  sa_device_t* device = sa_device_cast(base_device);
  return device->device_allocator;
}

static void iree_hal_sync_replace_device_allocator(
    iree_hal_device_t* base_device, iree_hal_allocator_t* new_allocator) {
  sa_device_t* device = sa_device_cast(base_device);
  iree_hal_allocator_retain(new_allocator);
  iree_hal_allocator_release(device->device_allocator);
  device->device_allocator = new_allocator;
}

static void iree_hal_sync_replace_channel_provider(
    iree_hal_device_t* base_device, iree_hal_channel_provider_t* new_provider) {
  sa_device_t* device = sa_device_cast(base_device);
  iree_hal_channel_provider_retain(new_provider);
  iree_hal_channel_provider_release(device->channel_provider);
  device->channel_provider = new_provider;
}

static iree_status_t sa_device_trim(iree_hal_device_t* base_device) {
  sa_device_t* device = sa_device_cast(base_device);
  return iree_hal_allocator_trim(device->device_allocator);
}

static iree_status_t sa_device_query_i64(
    iree_hal_device_t* base_device, iree_string_view_t category,
    iree_string_view_t key, int64_t* out_value) {
  sa_device_t* device = sa_device_cast(base_device);
  *out_value = 0;

  if (iree_string_view_equal(category, IREE_SV("hal.device.id"))) {
    *out_value =
        iree_string_view_match_pattern(device->identifier, key) ? 1 : 0;
    return iree_ok_status();
  }

  if (iree_string_view_equal(category, IREE_SV("hal.executable.format"))) {
    *out_value =
        iree_hal_query_any_executable_loader_support(
            device->loader_count, device->loaders, /*caching_mode=*/0, key)
            ? 1
            : 0;
    return iree_ok_status();
  }

  if (iree_string_view_equal(category, IREE_SV("hal.device"))) {
    if (iree_string_view_equal(key, IREE_SV("concurrency"))) {
      *out_value = 1;
      return iree_ok_status();
    }
  } else if (iree_string_view_equal(category, IREE_SV("hal.dispatch"))) {
    if (iree_string_view_equal(key, IREE_SV("concurrency"))) {
      *out_value = 1;
      return iree_ok_status();
    }
  } else if (iree_string_view_equal(category, IREE_SV("hal.cpu"))) {
    return iree_cpu_lookup_data_by_key(key, out_value);
  }

  return iree_make_status(
      IREE_STATUS_NOT_FOUND,
      "unknown device configuration key value '%.*s :: %.*s'",
      (int)category.size, category.data, (int)key.size, key.data);
}

static iree_status_t sa_device_query_capabilities(
    iree_hal_device_t* base_device,
    iree_hal_device_capabilities_t* out_capabilities) {
  memset(out_capabilities, 0, sizeof(*out_capabilities));
  return iree_ok_status();
}

static const iree_hal_device_topology_info_t*
sa_device_topology_info(iree_hal_device_t* base_device) {
  sa_device_t* device = sa_device_cast(base_device);
  return &device->topology_info;
}

static iree_status_t sa_device_refine_topology_edge(
    iree_hal_device_t* src_device, iree_hal_device_t* dst_device,
    iree_hal_topology_edge_t* edge) {
  return iree_ok_status();
}

static iree_status_t sa_device_assign_topology_info(
    iree_hal_device_t* base_device,
    const iree_hal_device_topology_info_t* topology_info) {
  sa_device_t* device = sa_device_cast(base_device);
  // A device may be regrouped: retire the earlier assignment (NULL only does that).
  sa_device_clear_topology_info(device);
  if (!topology_info) return iree_ok_status();
  iree_async_frontier_tracker_t* tracker = topology_info->frontier.tracker;
  iree_async_axis_t axis = topology_info->frontier.base_axis;
  IREE_RETURN_IF_ERROR(iree_async_frontier_tracker_register_axis(tracker, axis, /*semaphore=*/NULL));
  device->topology_info = *topology_info;
  device->frontier_tracker = tracker;
  device->axis = axis;
  iree_async_frontier_tracker_retain(tracker);
  return iree_ok_status();
}

static iree_status_t sa_device_create_channel(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    iree_hal_channel_params_t params, iree_hal_channel_t** out_channel) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "collectives not implemented");
}

static iree_status_t sa_device_create_command_buffer(
    iree_hal_device_t* base_device, iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t command_categories,
    iree_hal_queue_affinity_t queue_affinity, iree_host_size_t binding_capacity,
    iree_hal_command_buffer_t** out_command_buffer) {
  if (iree_all_bits_set(mode,
                        IREE_HAL_COMMAND_BUFFER_MODE_ALLOW_INLINE_EXECUTION)) {
    return sa_command_buffer_create(iree_hal_device_allocator(base_device), mode, command_categories,
                                    queue_affinity, iree_hal_device_host_allocator(base_device),
                                    out_command_buffer);
  } else {
    sa_device_t* device = sa_device_cast(base_device);
    return iree_hal_deferred_command_buffer_create(
        iree_hal_device_allocator(base_device), mode, command_categories,
        queue_affinity, binding_capacity, &device->large_block_pool,
        device->host_allocator, out_command_buffer);
  }
}

static iree_status_t sa_device_create_event(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    iree_hal_event_flags_t flags, iree_hal_event_t** out_event) {
  return iree_hal_sync_event_create(queue_affinity, flags,
                                    iree_hal_device_host_allocator(base_device),
                                    out_event);
}

static iree_status_t sa_device_create_executable_cache(
    iree_hal_device_t* base_device, iree_string_view_t identifier,
    iree_hal_executable_cache_t** out_executable_cache) {
  sa_device_t* device = sa_device_cast(base_device);
  return iree_hal_local_executable_cache_create(
      identifier, /*worker_capacity=*/1, device->loader_count, device->loaders,
      iree_hal_device_host_allocator(base_device), out_executable_cache);
}

static iree_status_t sa_device_import_file(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    iree_hal_memory_access_t access, iree_io_file_handle_t* handle,
    iree_hal_external_file_flags_t flags, iree_hal_file_t** out_file) {
  return iree_hal_file_from_handle(
      iree_hal_device_allocator(base_device), queue_affinity, access, handle,
      /*proactor=*/NULL, iree_hal_device_host_allocator(base_device), out_file);
}

static iree_status_t sa_device_create_semaphore(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    uint64_t initial_value, iree_hal_semaphore_flags_t flags,
    iree_hal_semaphore_t** out_semaphore) {
  sa_device_t* device = sa_device_cast(base_device);
  return iree_hal_sync_semaphore_create(device->proactor, queue_affinity, initial_value, flags,
                                        device->host_allocator, out_semaphore);
}

static iree_hal_semaphore_compatibility_t
sa_device_query_semaphore_compatibility(
    iree_hal_device_t* base_device, iree_hal_semaphore_t* semaphore) {
  // The synchronous submission queue handles all semaphores as if host-side.
  return IREE_HAL_SEMAPHORE_COMPATIBILITY_HOST_ONLY;
}

static iree_status_t sa_device_query_queue_pool_backend(iree_hal_device_t* base_device,
                                                        iree_hal_queue_affinity_t queue_affinity,
                                                        iree_hal_queue_pool_backend_t* out_backend) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "sa: queue pools (device memory comes from the sa allocator's window)");
}

// Device memory is the accelerator's window (sim: the shared file; board: the
// CMA buffer): every allocation comes from the device allocator, a pool given
// with the request is not used.
static iree_status_t sa_device_queue_alloca(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_pool_t* pool, iree_hal_buffer_params_t params,
    iree_device_size_t allocation_size, iree_hal_alloca_flags_t flags,
    iree_hal_buffer_t** IREE_RESTRICT out_buffer) {
  sa_device_t* device = sa_device_cast(base_device);
  IREE_RETURN_IF_ERROR(sa_device_queue_op_begin(wait_semaphore_list));
  iree_hal_buffer_t* buffer = NULL;
  iree_status_t status = iree_hal_allocator_allocate_buffer(device->device_allocator, params, allocation_size, &buffer);
  status = sa_device_queue_op_end(device, signal_semaphore_list, status);
  if (iree_status_is_ok(status)) {
    *out_buffer = buffer;
  } else {
    iree_hal_buffer_release(buffer);
  }
  return status;
}

static iree_status_t sa_device_queue_dealloca(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* buffer, iree_hal_dealloca_flags_t flags) {
  sa_device_t* device = sa_device_cast(base_device);
  IREE_RETURN_IF_ERROR(sa_device_queue_op_begin(wait_semaphore_list));
  return sa_device_queue_op_end(device, signal_semaphore_list, iree_ok_status());
}

// SA_ALLOC_TRACE: where a file read lands (the parameters).
static void sa_device_trace_read(iree_hal_buffer_t* target, iree_device_size_t offset, iree_device_size_t length,
                                 uint64_t file_offset) {
  sa_context_t* c = NULL;
  if (!sa_trace_on() || !length || !iree_status_is_ok(sa_context_get(&c))) return;
  iree_hal_buffer_mapping_t m;
  iree_status_t st = iree_hal_buffer_map_range(target, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ,
                                               offset, length, &m);
  if (!iree_status_is_ok(st)) {
    iree_status_ignore(st);
    return;
  }
  sa_trace_read(c, m.contents.data, length, file_offset);
  iree_status_ignore(iree_hal_buffer_unmap_range(&m));
}

// Device memory is host mapped and the queue is synchronous: a file is read
// straight into the target, a memory file copied from its storage.
static iree_status_t sa_device_queue_read(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_file_t* source_file, uint64_t source_offset,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_device_size_t length, iree_hal_read_flags_t flags) {
  IREE_RETURN_IF_ERROR(iree_hal_file_validate_access(source_file, IREE_HAL_MEMORY_ACCESS_READ));
  sa_device_trace_read(target_buffer, target_offset, length, source_offset);
  iree_hal_buffer_t* storage_buffer = iree_hal_file_storage_buffer(source_file);
  if (storage_buffer) {
    return iree_hal_device_queue_copy(base_device, queue_affinity, wait_semaphore_list, signal_semaphore_list,
                                      storage_buffer, (iree_device_size_t)source_offset, target_buffer, target_offset,
                                      length, IREE_HAL_COPY_FLAG_NONE);
  }
  if (!iree_hal_file_supports_synchronous_io(source_file)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "file does not support synchronous I/O");
  }
  sa_device_t* device = sa_device_cast(base_device);
  IREE_RETURN_IF_ERROR(sa_device_queue_op_begin(wait_semaphore_list));
  iree_status_t status =
      length ? iree_hal_file_read(source_file, source_offset, target_buffer, target_offset, length) : iree_ok_status();
  return sa_device_queue_op_end(device, signal_semaphore_list, status);
}

static iree_status_t sa_device_queue_write(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* source_buffer, iree_device_size_t source_offset,
    iree_hal_file_t* target_file, uint64_t target_offset,
    iree_device_size_t length, iree_hal_write_flags_t flags) {
  IREE_RETURN_IF_ERROR(iree_hal_file_validate_access(target_file, IREE_HAL_MEMORY_ACCESS_WRITE));
  iree_hal_buffer_t* storage_buffer = iree_hal_file_storage_buffer(target_file);
  if (storage_buffer) {
    return iree_hal_device_queue_copy(base_device, queue_affinity, wait_semaphore_list, signal_semaphore_list,
                                      source_buffer, source_offset, storage_buffer, (iree_device_size_t)target_offset,
                                      length, IREE_HAL_COPY_FLAG_NONE);
  }
  if (!iree_hal_file_supports_synchronous_io(target_file)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "file does not support synchronous I/O");
  }
  sa_device_t* device = sa_device_cast(base_device);
  IREE_RETURN_IF_ERROR(sa_device_queue_op_begin(wait_semaphore_list));
  iree_status_t status =
      length ? iree_hal_file_write(target_file, target_offset, source_buffer, source_offset, length) : iree_ok_status();
  return sa_device_queue_op_end(device, signal_semaphore_list, status);
}

static iree_status_t sa_device_queue_host_call(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_host_call_t call, const uint64_t args[4],
    iree_hal_host_call_flags_t flags) {
  sa_device_t* device = sa_device_cast(base_device);
  // Wait for all dependencies.
  IREE_RETURN_IF_ERROR(sa_device_queue_op_begin(wait_semaphore_list));

  // If non-blocking then immediately signal the dependencies instead of letting
  // the call do it. We don't expect this to allow more work to proceed in the
  // sync device case _on this device_ but it may on others.
  const bool is_nonblocking =
      iree_any_bit_set(flags, IREE_HAL_HOST_CALL_FLAG_NON_BLOCKING);
  if (is_nonblocking) {
    // NOTE: the signals can fail in which case we never perform the call.
    // That's ok as failure to signal is considered a device-loss/death
    // situation as there's no telling what has gone wrong.
    IREE_RETURN_IF_ERROR(iree_hal_semaphore_list_signal(signal_semaphore_list, /*frontier=*/NULL));
    sa_device_advance_frontier(device);
  }

  // Issue the call.
  iree_hal_host_call_context_t context = {
      .device = base_device,
      .queue_affinity = queue_affinity,
      .signal_semaphore_list = is_nonblocking ? iree_hal_semaphore_list_empty()
                                              : signal_semaphore_list,
  };
  iree_status_t call_status = call.fn(call.user_data, args, &context);

  if (is_nonblocking || iree_status_code(call_status) == IREE_STATUS_DEFERRED) {
    // User callback will signal in the future (or they are fire-and-forget).
    iree_status_free(call_status);
    return iree_ok_status();
  } else if (iree_status_is_ok(call_status)) {
    // Signal callback completed synchronously.
    IREE_RETURN_IF_ERROR(iree_hal_semaphore_list_signal(signal_semaphore_list, /*frontier=*/NULL));
    sa_device_advance_frontier(device);
    return iree_ok_status();
  } else {
    // If the call failed we need to fail all dependent semaphores to propagate
    // the error.
    if (device->frontier_tracker)
      iree_async_frontier_tracker_fail_axis(device->frontier_tracker, device->axis,
                                            iree_status_from_code(iree_status_code(call_status)));
    iree_hal_semaphore_list_fail(signal_semaphore_list, call_status);
    return iree_ok_status();
  }
}

static iree_status_t sa_device_apply_deferred_command_buffer(
    sa_device_t* device, iree_hal_command_buffer_t* command_buffer,
    iree_hal_buffer_binding_table_t binding_table) {
  // If there were no deferred command buffers no-op this call - they've already
  // been issued.
  if (!command_buffer ||
      !iree_hal_deferred_command_buffer_isa(command_buffer)) {
    return iree_ok_status();
  }

  // Stack allocate storage for an inline command buffer we'll use to replay
  // the deferred command buffers. We want to reset it between each apply so
  // that we don't get state carrying across.
  // replay into an sa command buffer: the dispatches become one list
  iree_hal_command_buffer_mode_t mode = iree_hal_command_buffer_mode(command_buffer) |
                                        IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT |
                                        IREE_HAL_COMMAND_BUFFER_MODE_ALLOW_INLINE_EXECUTION |
                                        (iree_hal_buffer_binding_table_is_empty(binding_table)
                                             ? IREE_HAL_COMMAND_BUFFER_MODE_UNVALIDATED
                                             : 0);
  iree_host_size_t storage_size = sa_command_buffer_size(mode, 0);
  iree_byte_span_t storage = iree_make_byte_span(iree_alloca(storage_size), storage_size);
  iree_hal_command_buffer_t* sa_cb = NULL;
  IREE_RETURN_IF_ERROR(sa_command_buffer_initialize(device->device_allocator, mode,
                                                    iree_hal_command_buffer_allowed_categories(command_buffer),
                                                    IREE_HAL_QUEUE_AFFINITY_ANY, device->host_allocator, storage,
                                                    &sa_cb));
  iree_status_t status = iree_hal_deferred_command_buffer_apply(command_buffer, sa_cb, binding_table);
  sa_command_buffer_deinitialize(sa_cb);
  return status;
}

static iree_status_t sa_device_queue_execute(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_buffer_binding_table_t binding_table,
    iree_hal_execute_flags_t flags) {
  sa_device_t* device = sa_device_cast(base_device);

  IREE_RETURN_IF_ERROR(sa_device_queue_op_begin(wait_semaphore_list));
  // Run the deferred command buffer (one recorded inline already ran).
  iree_status_t status = sa_device_apply_deferred_command_buffer(device, command_buffer, binding_table);
  return sa_device_queue_op_end(device, signal_semaphore_list, status);
}

static iree_status_t sa_device_queue_flush(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity) {
  // Currently unused; we flush as submissions are made.
  return iree_ok_status();
}

static iree_status_t sa_device_profiling_begin(
    iree_hal_device_t* base_device,
    const iree_hal_device_profiling_options_t* options) {
  // Unimplemented (and that's ok).
  // We could hook in to vendor APIs (Intel/ARM/etc) or generic perf infra:
  // https://man7.org/linux/man-pages/man2/perf_event_open.2.html
  // Capturing things like:
  //   PERF_COUNT_HW_CPU_CYCLES / PERF_COUNT_HW_INSTRUCTIONS
  //   PERF_COUNT_HW_CACHE_REFERENCES / PERF_COUNT_HW_CACHE_MISSES
  //   etc
  // TODO(benvanik): shared iree/hal/local/profiling implementation of this.
  return iree_ok_status();
}

static iree_status_t sa_device_profiling_flush(
    iree_hal_device_t* base_device) {
  // Unimplemented (and that's ok).
  return iree_ok_status();
}

static iree_status_t sa_device_profiling_end(
    iree_hal_device_t* base_device) {
  // Unimplemented (and that's ok).
  return iree_ok_status();
}

static iree_status_t sa_device_external_capture_begin(
    iree_hal_device_t* base_device, const iree_hal_device_external_capture_options_t* options) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED, "sa: external capture");
}

static iree_status_t sa_device_external_capture_end(iree_hal_device_t* base_device) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED, "sa: external capture");
}

static const iree_hal_device_vtable_t sa_device_vtable = {
    .destroy = sa_device_destroy,
    .id = sa_device_id,
    .host_allocator = sa_device_host_allocator,
    .device_allocator = sa_device_allocator,
    .replace_device_allocator = iree_hal_sync_replace_device_allocator,
    .replace_channel_provider = iree_hal_sync_replace_channel_provider,
    .trim = sa_device_trim,
    .query_i64 = sa_device_query_i64,
    .query_capabilities = sa_device_query_capabilities,
    .topology_info = sa_device_topology_info,
    .refine_topology_edge = sa_device_refine_topology_edge,
    .assign_topology_info = sa_device_assign_topology_info,
    .create_channel = sa_device_create_channel,
    .create_command_buffer = sa_device_create_command_buffer,
    .create_event = sa_device_create_event,
    .create_executable_cache = sa_device_create_executable_cache,
    .import_file = sa_device_import_file,
    .create_semaphore = sa_device_create_semaphore,
    .query_semaphore_compatibility =
        sa_device_query_semaphore_compatibility,
    .query_queue_pool_backend = sa_device_query_queue_pool_backend,
    .queue_alloca = sa_device_queue_alloca,
    .queue_dealloca = sa_device_queue_dealloca,
    .queue_fill = iree_hal_device_queue_emulated_fill,
    .queue_update = iree_hal_device_queue_emulated_update,
    .queue_copy = iree_hal_device_queue_emulated_copy,
    .queue_read = sa_device_queue_read,
    .queue_write = sa_device_queue_write,
    .queue_host_call = sa_device_queue_host_call,
    .queue_dispatch = iree_hal_device_queue_emulated_dispatch,
    .queue_execute = sa_device_queue_execute,
    .queue_flush = sa_device_queue_flush,
    .profiling_begin = sa_device_profiling_begin,
    .profiling_flush = sa_device_profiling_flush,
    .profiling_end = sa_device_profiling_end,
    .external_capture_begin = sa_device_external_capture_begin,
    .external_capture_end = sa_device_external_capture_end,
};
