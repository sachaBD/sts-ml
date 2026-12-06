cmake_minimum_required(VERSION 3.25)

project(sts_combat_rl VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Link-time optimization for everything below, sts_lightspeed included: its many small out-of-line accessors
# (CardInstance / Monster getters) get inlined across files: ~1.47x search throughput, identical results.
# Opt out with -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF.
if(NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT ipo_supported OUTPUT ipo_error)
    if(ipo_supported)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
    else()
        message(WARNING "LTO not supported, building without it: ${ipo_error}")
    endif()
endif()

# The simulator: the sibling ../lightspeed checkout.
set(STS_LIGHTSPEED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../lightspeed" CACHE PATH "sts_lightspeed checkout")
# Patch the pinned simulator in the build tree. Actors share the library,
# and full runs can exhaust relic pools or reach the fixed deck capacity.
set(STSRL_LIGHTSPEED_SOURCE "${STS_LIGHTSPEED_DIR}")
set(STSRL_BATTLE_HEADER "include/combat/BattleContext.h")
set(STSRL_GAME_SOURCE "src/game/GameContext.cpp")
set(STSRL_DECK_SOURCE "src/game/Deck.cpp")
file(READ "${STS_LIGHTSPEED_DIR}/${STSRL_BATTLE_HEADER}" STSRL_BATTLE_TEXT)
file(READ "${STS_LIGHTSPEED_DIR}/${STSRL_GAME_SOURCE}" STSRL_GAME_TEXT)
file(READ "${STS_LIGHTSPEED_DIR}/${STSRL_DECK_SOURCE}" STSRL_DECK_TEXT)
string(REPLACE "inline static int sum = 0;" "inline static thread_local int sum = 0;"
       STSRL_BATTLE_PATCHED "${STSRL_BATTLE_TEXT}")
set(STSRL_GAME_PATCHED "${STSRL_GAME_TEXT}")
if(STSRL_GAME_TEXT MATCHES "std::vector<RelicId> [*]vec;")
    string(REPLACE "std::vector<RelicId> *vec;" "std::vector<RelicId> *vec = nullptr;"
           STSRL_GAME_PATCHED "${STSRL_GAME_PATCHED}")
    string(REPLACE "    if (fromFront) {
        retVal = vec->front();"
           "    if (!vec) return retVal;
    if (fromFront) {
        retVal = vec->front();"
           STSRL_GAME_PATCHED "${STSRL_GAME_PATCHED}")
endif()
string(REPLACE "void Deck::obtain(GameContext &gc, Card card, int count) {
    const auto type = card.getType();"
       "void Deck::obtain(GameContext &gc, Card card, int count) {
    if (count > MAX_SIZE - size()) throw std::length_error(\"LightSpeed deck capacity exceeded\");
    const auto type = card.getType();"
       STSRL_DECK_PATCHED "${STSRL_DECK_TEXT}")
if(NOT STSRL_DECK_TEXT STREQUAL STSRL_DECK_PATCHED)
    string(PREPEND STSRL_DECK_PATCHED "#include <stdexcept>
")
endif()
if(NOT STSRL_BATTLE_TEXT STREQUAL STSRL_BATTLE_PATCHED OR NOT STSRL_GAME_TEXT STREQUAL STSRL_GAME_PATCHED
   OR NOT STSRL_DECK_TEXT STREQUAL STSRL_DECK_PATCHED)
    set(STSRL_LIGHTSPEED_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/lightspeed-threaded")
    file(COPY "${STS_LIGHTSPEED_DIR}/src" "${STS_LIGHTSPEED_DIR}/include" "${STS_LIGHTSPEED_DIR}/json"
              "${STS_LIGHTSPEED_DIR}/tests" "${STS_LIGHTSPEED_DIR}/CMakeLists.txt"
         DESTINATION "${STSRL_LIGHTSPEED_SOURCE}"
         PATTERN "BattleContext.h" EXCLUDE PATTERN "GameContext.cpp" EXCLUDE PATTERN "Deck.cpp" EXCLUDE)
    file(CONFIGURE OUTPUT "${STSRL_LIGHTSPEED_SOURCE}/${STSRL_BATTLE_HEADER}"
         CONTENT "${STSRL_BATTLE_PATCHED}" @ONLY)
    file(CONFIGURE OUTPUT "${STSRL_LIGHTSPEED_SOURCE}/${STSRL_GAME_SOURCE}"
         CONTENT "${STSRL_GAME_PATCHED}" @ONLY)
    file(CONFIGURE OUTPUT "${STSRL_LIGHTSPEED_SOURCE}/${STSRL_DECK_SOURCE}"
         CONTENT "${STSRL_DECK_PATCHED}" @ONLY)
    file(GLOB_RECURSE STSRL_LIGHTSPEED_FILES CONFIGURE_DEPENDS
         "${STS_LIGHTSPEED_DIR}/src/*" "${STS_LIGHTSPEED_DIR}/include/*" "${STS_LIGHTSPEED_DIR}/json/*"
         "${STS_LIGHTSPEED_DIR}/tests/*")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                 "${STSRL_LIGHTSPEED_FILES}" "${STS_LIGHTSPEED_DIR}/CMakeLists.txt")
endif()
add_subdirectory("${STSRL_LIGHTSPEED_SOURCE}" "${CMAKE_CURRENT_BINARY_DIR}/sts_lightspeed")

# The rules of a fight as a player sees them, and building a fight from its saved start.
add_library(combat_environment STATIC environments/combat/public.cpp environments/combat/fight_start.cpp
    environments/combat/view.cpp environments/combat/state_codec.cpp environments/combat/state_store.cpp
    environments/combat/turn_state.cpp environments/combat/combat_state.cpp)
target_include_directories(combat_environment PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(combat_environment PUBLIC sts_lightspeed)
target_compile_options(combat_environment PRIVATE -Wall -Wextra -Wpedantic)

# Fixed fights used only by tests.
add_library(combat_scenarios STATIC environments/combat/scenarios/jaw_worm.cpp)
target_link_libraries(combat_scenarios PUBLIC sts_lightspeed)
target_include_directories(combat_scenarios PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

enable_testing()
# GoogleTest for native unit tests, pinned and built with the project (no system install needed).
include(FetchContent)
FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926 DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

add_executable(combat_public_test environments/combat/public_test.cpp)
target_link_libraries(combat_public_test PRIVATE combat_environment combat_scenarios GTest::gtest_main)
target_compile_options(combat_public_test PRIVATE -Wall -Wextra -Wpedantic)
gtest_discover_tests(combat_public_test PROPERTIES TIMEOUT 10)

add_executable(combat_state_store_test environments/combat/state_store_test.cpp)
target_link_libraries(combat_state_store_test PRIVATE combat_environment GTest::gtest_main)
target_compile_options(combat_state_store_test PRIVATE -Wall -Wextra -Wpedantic)
gtest_discover_tests(combat_state_store_test PROPERTIES TIMEOUT 30)

add_executable(combat_turn_state_test environments/combat/turn_state_test.cpp)
target_link_libraries(combat_turn_state_test PRIVATE combat_environment combat_scenarios GTest::gtest_main)
target_compile_options(combat_turn_state_test PRIVATE -Wall -Wextra -Wpedantic)
gtest_discover_tests(combat_turn_state_test PROPERTIES TIMEOUT 10)

add_executable(combat_state_test environments/combat/combat_state_test.cpp)
target_link_libraries(combat_state_test PRIVATE combat_environment GTest::gtest_main)
target_compile_options(combat_state_test PRIVATE -Wall -Wextra -Wpedantic)
gtest_discover_tests(combat_state_test PROPERTIES TIMEOUT 10)

# toml++ reads the TOML files the native code is given (nn_play's settings, the exported model directory), pinned.
FetchContent_Declare(tomlplusplus URL https://github.com/marzer/tomlplusplus/archive/refs/tags/v3.4.0.tar.gz
    URL_HASH SHA256=8517f65938a4faae9ccf8ebb36631a38c1cadfb5efa85d9a72e15b9e97d25155 DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(tomlplusplus)


# Colocated Python tests share CTest with native checks. Never recurse through runs/ output trees.
set(STSRL_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python3" CACHE FILEPATH "Python interpreter for tests")
file(GLOB_RECURSE python_test_files CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
    "agents/test_*.py" "infra/test_*.py" "environments/test_*.py" "apps/test_*.py")
file(GLOB run_test_files CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "runs/test_*.py")
list(APPEND python_test_files ${run_test_files})
file(RELATIVE_PATH python_test_build_dir "${CMAKE_CURRENT_SOURCE_DIR}/build" "${CMAKE_CURRENT_BINARY_DIR}")
foreach(test_file IN LISTS python_test_files)
    string(REGEX REPLACE "\\.py$" "" test_module "${test_file}")
    string(REPLACE "/" "." test_module "${test_module}")
    add_test(NAME "python.${test_module}" COMMAND "${STSRL_PYTHON}" -m "${test_module}")
    set_tests_properties("python.${test_module}" PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR};STSRL_BUILD_DIR=${python_test_build_dir}"
        LABELS "python")
endforeach()

set(Python3_EXECUTABLE "${STSRL_PYTHON}")
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${STSRL_PYTHON}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(pybind11 CONFIG REQUIRED)

# Workers depend on inference, never the reverse.
add_subdirectory(infra/inference)
add_subdirectory(infra/workers)
add_subdirectory(agents/combat/search)
add_subdirectory(agents/combat/nn)
add_subdirectory(agents/combat/player)

add_subdirectory(apps/combat_inspector)
add_subdirectory(apps/voi_combat)
add_subdirectory(apps/fight_editor)

add_subdirectory(apps/thinking_eval)

add_subdirectory(environments/run)

add_subdirectory(apps/run_rl)
