cmake_minimum_required(VERSION 3.25)
project(turn_tree_browser LANGUAGES CXX)
include("../../common/wasm/combat.cmake")

add_executable(turn_tree bridge.cpp)
configure_combat_web(turn_tree createTurnTree turn_tree_json)
