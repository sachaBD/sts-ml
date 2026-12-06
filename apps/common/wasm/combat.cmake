if(NOT EMSCRIPTEN)
    message(FATAL_ERROR "Configure with emcmake cmake")
endif()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(STS_LIGHTSPEED_DIR "${ROOT}/../lightspeed" CACHE PATH "sts_lightspeed checkout")
set(STSRL_PYTHON "${ROOT}/.venv/bin/python" CACHE FILEPATH "Python for layout generation")
# The simulator's vendored JSON assumes std::array iterators are pointers; libc++ needs a newer header.
set(JSON_HEADER "${CMAKE_CURRENT_BINARY_DIR}/json/nlohmann/json.hpp")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/json/nlohmann")
file(DOWNLOAD "https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp"
    "${JSON_HEADER}" EXPECTED_HASH SHA256=aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63 TLS_VERIFY ON)
add_subdirectory("${STS_LIGHTSPEED_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/lightspeed")
target_include_directories(sts_lightspeed SYSTEM BEFORE PUBLIC "${CMAKE_CURRENT_BINARY_DIR}/json")
set(LAYOUT "${CMAKE_CURRENT_BINARY_DIR}/generated/agents/combat/nn/layout.hpp")
add_custom_command(OUTPUT "${LAYOUT}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated/agents/combat/nn"
    COMMAND "${STSRL_PYTHON}" "${ROOT}/agents/combat/nn/layout.py" "${LAYOUT}"
    DEPENDS "${ROOT}/agents/combat/nn/layout.py" "${ROOT}/agents/combat/nn/layout.toml")
add_library(combat_web STATIC "${LAYOUT}"
    ${ROOT}/infra/inference/web/predict.cpp
    ${ROOT}/agents/combat/player/decision.cpp
    ${ROOT}/agents/combat/player/targets.cpp
    ${ROOT}/agents/combat/nn/features.cpp
    ${ROOT}/agents/combat/nn/tokens.cpp
    ${ROOT}/agents/combat/nn/entity/encoding.cpp
    ${ROOT}/agents/combat/nn/inventory/encoding.cpp
    ${ROOT}/environments/combat/public.cpp
    ${ROOT}/environments/combat/view.cpp
    ${ROOT}/environments/combat/fight_start.cpp
    ${ROOT}/environments/combat/turn_state.cpp
    ${ROOT}/environments/combat/combat_state.cpp)
target_include_directories(combat_web PUBLIC "${ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(combat_web PUBLIC sts_lightspeed)
target_compile_options(sts_lightspeed PRIVATE -fexceptions -include algorithm)
target_compile_options(combat_web PRIVATE -fexceptions -fexperimental-library)

function(configure_combat_web target factory entry)
    target_link_libraries(${target} PRIVATE combat_web)
    # Emscripten's libc++ still gates std::osyncstream behind this flag.
    target_compile_options(${target} PRIVATE -fexceptions -fexperimental-library)
    target_link_options(${target} PRIVATE -fexceptions --no-entry
        "-sMODULARIZE=1" "-sEXPORT_NAME=${factory}" "-sENVIRONMENT=worker,node"
        "-sEXPORTED_FUNCTIONS=['_${entry}']" "-sEXPORTED_RUNTIME_METHODS=['ccall']"
        "-sASYNCIFY=1" "-sASYNCIFY_STACK_SIZE=1048576"
        "-sALLOW_MEMORY_GROWTH=1" "-sSTACK_SIZE=16777216" "-sINITIAL_MEMORY=67108864")
endfunction()
