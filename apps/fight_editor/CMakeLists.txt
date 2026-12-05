add_executable(fight_editor_step combat_step.cpp)
target_link_libraries(fight_editor_step PRIVATE player_decision)
target_compile_options(fight_editor_step PRIVATE -Wall -Wextra -Wpedantic)
