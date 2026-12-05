add_library(bayesian_max_backup STATIC bayesian_max_backup.cpp forced_root_backup.cpp deterministic_backup.cpp)
target_include_directories(bayesian_max_backup PUBLIC "${PROJECT_SOURCE_DIR}")
target_compile_options(bayesian_max_backup PRIVATE -Wall -Wextra -Wpedantic)

add_executable(bayesian_max_backup_test bayesian_max_backup_test.cpp deterministic_backup_test.cpp)
target_link_libraries(bayesian_max_backup_test PRIVATE bayesian_max_backup GTest::gtest_main)
target_compile_options(bayesian_max_backup_test PRIVATE -Wall -Wextra -Wpedantic)
gtest_discover_tests(bayesian_max_backup_test PROPERTIES TIMEOUT 10)
