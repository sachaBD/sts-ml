cmake_minimum_required(VERSION 3.25)
project(voi_browser LANGUAGES CXX)
include("../../common/wasm/combat.cmake")

add_executable(voi bridge.cpp ../session.cpp)
configure_combat_web(voi createVoi voi_json)
