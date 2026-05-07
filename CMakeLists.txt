cmake_minimum_required(VERSION 3.10)
project(bert_inference C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Dev mode: pure C, no dependencies
add_executable(bert bert.c)
target_link_libraries(bert m)

# Installation mode: ZeroMQ + liblo
find_package(PkgConfig REQUIRED)
pkg_check_modules(ZMQ REQUIRED libzmq)
pkg_check_modules(LO REQUIRED liblo)

add_executable(bert_install bert.c)
target_compile_definitions(bert_install PRIVATE INSTALLATION_MODE)
target_include_directories(bert_install PRIVATE
    ${ZMQ_INCLUDE_DIRS}
    ${LO_INCLUDE_DIRS}
)
target_link_libraries(bert_install
    m
    ${ZMQ_LIBRARIES}
    ${LO_LIBRARIES}
)
target_link_directories(bert_install PRIVATE
    ${ZMQ_LIBRARY_DIRS}
    ${LO_LIBRARY_DIRS}
)
