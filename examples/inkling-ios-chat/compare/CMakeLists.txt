cmake_minimum_required(VERSION 3.21)
project(Qwen4Comparison LANGUAGES C OBJCXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "iOS" OR CMAKE_OSX_SYSROOT MATCHES "[Ss]imulator")
    message(FATAL_ERROR "The comparison requires a physical iOS device.")
endif()

set(QWEN4_BUNDLE_ID "com.atomicengine.qwen4" CACHE STRING "Dedicated Qwen4Chat test bundle ID")
set(QWEN4_FRAMEWORK "" CACHE PATH "Path to a built iOS comparison framework")
set(QWEN4_HEADERS "" CACHE PATH "Public headers if not packaged in the framework")
get_filename_component(framework "${QWEN4_FRAMEWORK}" NAME)
if(framework STREQUAL "MillieFlashRuntime.framework")
    set(mode ATOMIC_COMPARE_MILLIE)
    if(NOT EXISTS "${QWEN4_FRAMEWORK}/metal-profile.json")
        message(FATAL_ERROR "Missing matching Millie Metal profile")
    endif()
elseif(framework STREQUAL "AtomicInkling.framework")
    set(mode ATOMIC_COMPARE_FRAMEWORK)
else()
    message(FATAL_ERROR "Set QWEN4_FRAMEWORK to AtomicInkling.framework or MillieFlashRuntime.framework")
endif()

# Isolate the framework's own llama.cpp and Metal resources from this checkout.
add_executable(Qwen4Chat MACOSX_BUNDLE ../main.mm Comparison.mm)
target_compile_definitions(Qwen4Chat PRIVATE ATOMIC_QWEN4_CHAT=1 ${mode}=1)
target_compile_options(Qwen4Chat PRIVATE -fobjc-arc)
target_include_directories(Qwen4Chat PRIVATE .. "${QWEN4_FRAMEWORK}/Headers" ${QWEN4_HEADERS})
target_link_libraries(Qwen4Chat PRIVATE "${QWEN4_FRAMEWORK}" "-framework UIKit" "-framework Foundation")
set_target_properties(Qwen4Chat PROPERTIES
    OBJCXX_STANDARD 17
    OBJCXX_STANDARD_REQUIRED YES
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/../DeviceInfo.plist.in"
    MACOSX_BUNDLE_GUI_IDENTIFIER "${QWEN4_BUNDLE_ID}"
    MACOSX_BUNDLE_BUNDLE_NAME "Qwen4 Lab"
    XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "${QWEN4_BUNDLE_ID}"
    XCODE_ATTRIBUTE_TARGETED_DEVICE_FAMILY 1
    XCODE_ATTRIBUTE_CODE_SIGN_STYLE Automatic
    XCODE_GENERATE_SCHEME TRUE
    XCODE_EMBED_FRAMEWORKS "${QWEN4_FRAMEWORK}"
    XCODE_EMBED_FRAMEWORKS_CODE_SIGN_ON_COPY YES
    XCODE_ATTRIBUTE_LD_RUNPATH_SEARCH_PATHS "@executable_path/Frameworks")
if(NOT CMAKE_GENERATOR STREQUAL "Xcode")
    target_link_options(Qwen4Chat PRIVATE "-Wl,-rpath,@executable_path/Frameworks")
    add_custom_command(TARGET Qwen4Chat POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${QWEN4_FRAMEWORK}"
                "$<TARGET_BUNDLE_DIR:Qwen4Chat>/Frameworks/${framework}" VERBATIM)
endif()
