if(TARGET nn_network)
    add_executable(run_play native_collect.cpp)
    target_link_libraries(run_play PRIVATE run_environment nn_network infra_actors CLI11::CLI11)
    target_compile_options(run_play PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME full_run_collector
        COMMAND "${STSRL_PYTHON}" -m apps.run_rl.native_collect_test $<TARGET_FILE:run_play>)
    set_tests_properties(full_run_collector PROPERTIES
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        ENVIRONMENT "STSRL_BUILD_DIR=${python_test_build_dir}"
        TIMEOUT 75)
endif()
