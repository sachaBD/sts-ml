# The same native combat decision and token code also serves the full-run environment.
set_target_properties(player_decision PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(run_environment STATIC run.cpp megacrit.cpp continuation.cpp)
set_target_properties(run_environment PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(run_environment PUBLIC player_decision)
target_compile_options(run_environment PRIVATE -Wall -Wextra -Wpedantic)
pybind11_add_module(_run_env bridge.cpp)
target_link_libraries(_run_env PRIVATE run_environment)
target_compile_options(_run_env PRIVATE -Wall -Wextra -Wpedantic)

add_executable(run_simulator_limits_test simulator_limits_test.cpp)
target_link_libraries(run_simulator_limits_test PRIVATE run_environment GTest::gtest_main)
gtest_discover_tests(run_simulator_limits_test PROPERTIES TIMEOUT 10)
