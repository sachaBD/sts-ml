add_executable(fight_editor_turn turn_builder.cpp)
target_link_libraries(fight_editor_turn PRIVATE player_decision)
target_compile_options(fight_editor_turn PRIVATE -Wall -Wextra -Wpedantic)
