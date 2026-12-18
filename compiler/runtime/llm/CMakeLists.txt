# libsa_llm: the step interface for LLM frameworks
# (integrations/llama_vllm_framework_integration.md §4), added by
# compiler/runtime/sa/CMakeLists.txt.
#   sa_llm         static, linked into sa-llm-run
#   sa_llm_shared  libsa_llm.so: only the sa_llm_* functions exported (the IREE
#                  runtime inside is built with hidden visibility); on aarch64
#                  with glibc_compat.c so that it loads under the board's glibc 2.35

set(_SA_LLM_DEPS iree::base iree::base::tooling::flags iree::hal iree::tooling::context_util
    iree::modules::hal::types iree::vm sa_runtime::hal_driver)

add_library(sa_llm STATIC ${CMAKE_CURRENT_LIST_DIR}/sa_llm.c)
target_include_directories(sa_llm PUBLIC ${CMAKE_CURRENT_LIST_DIR} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../sa)
target_link_libraries(sa_llm PUBLIC ${_SA_LLM_DEPS})

set(_SA_LLM_SHARED_SRCS ${CMAKE_CURRENT_LIST_DIR}/sa_llm.c)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
  list(APPEND _SA_LLM_SHARED_SRCS ${CMAKE_CURRENT_LIST_DIR}/glibc_compat.c)
endif()
add_library(sa_llm_shared SHARED ${_SA_LLM_SHARED_SRCS})
set_target_properties(sa_llm_shared PROPERTIES OUTPUT_NAME sa_llm C_VISIBILITY_PRESET hidden)
target_compile_definitions(sa_llm_shared PRIVATE SA_LLM_BUILD_SHARED)
target_include_directories(sa_llm_shared PRIVATE ${CMAKE_CURRENT_LIST_DIR} ${CMAKE_CURRENT_LIST_DIR}/../sa)
target_link_libraries(sa_llm_shared PRIVATE ${_SA_LLM_DEPS})
target_link_options(sa_llm_shared PRIVATE -Wl,--no-undefined)

# The remote engine (§8.2, sa_llm_proto.h):
#   sa_llm_remote  libsa_llm_remote.so: the same sa_llm_* API over TCP, no IREE
#                  (a framework on the host opens "tcp://HOST:PORT")
#   sa-llm-server  the engine behind a socket (on the board under board_launcher.py)
add_library(sa_llm_remote SHARED ${CMAKE_CURRENT_LIST_DIR}/sa_llm_remote.c)
set_target_properties(sa_llm_remote PROPERTIES C_VISIBILITY_PRESET hidden)
target_compile_definitions(sa_llm_remote PRIVATE SA_LLM_BUILD_SHARED)
target_include_directories(sa_llm_remote PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_link_options(sa_llm_remote PRIVATE -Wl,--no-undefined)

add_executable(sa-llm-server ${CMAKE_CURRENT_LIST_DIR}/sa_llm_server.c)
target_include_directories(sa-llm-server PRIVATE ${CMAKE_CURRENT_LIST_DIR} ${CMAKE_CURRENT_LIST_DIR}/../sa)
target_link_libraries(sa-llm-server PRIVATE sa_llm)
