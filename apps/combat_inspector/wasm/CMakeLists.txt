cmake_minimum_required(VERSION 3.25)
project(combat_browser LANGUAGES CXX)
include("../../common/wasm/combat.cmake")

add_executable(gumbel bridge.cpp
    ${ROOT}/apps/combat_inspector/inspection.cpp
    ${ROOT}/agents/combat/search/config.cpp
    ${ROOT}/agents/combat/search/gumbel/gumbel.cpp
    ${ROOT}/agents/combat/search/rollout_blend/rollout_blend.cpp)
configure_combat_web(gumbel createGumbel session_json)
