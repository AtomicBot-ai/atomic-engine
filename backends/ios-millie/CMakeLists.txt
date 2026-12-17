if(NOT CMAKE_SYSTEM_NAME STREQUAL "iOS" OR CMAKE_OSX_SYSROOT MATCHES "[Ss]imulator")
    message(FATAL_ERROR "The Millie backend requires an iOS device build")
endif()

# Millie has its own private llama.cpp/Metal implementation. Build it in a
# separate CMake tree and link only the Objective-C surface of its framework.
set(ATOMIC_MILLIE_FRAMEWORK "" CACHE PATH "Path to MillieFlashRuntime.framework")
set(ATOMIC_MILLIE_SOURCE "" CACHE PATH "Matching Millie Runtime checkout for notices and manifest")
set(flash "${ATOMIC_MILLIE_SOURCE}/tools/millie2/flash")
if(NOT EXISTS "${ATOMIC_MILLIE_FRAMEWORK}/Headers/Session.h" OR
   NOT EXISTS "${ATOMIC_MILLIE_FRAMEWORK}/metal-profile.json" OR
   NOT EXISTS "${flash}/qwen4-release.json")
    message(FATAL_ERROR "Supply ATOMIC_MILLIE_FRAMEWORK and ATOMIC_MILLIE_SOURCE for the iOS backend")
endif()
file(READ "${flash}/qwen4-release.json" manifest)
string(JSON revision GET "${manifest}" revision)
if(NOT revision STREQUAL "c429d2c0cffa1bc47aa49f2d749cb12ca8ad6308")
    message(FATAL_ERROR "Unexpected Millie Qwen4 model revision. Requalify the backend before updating.")
endif()
file(SHA256 "${ATOMIC_MILLIE_FRAMEWORK}/metal-profile.json" bundled_profile)
file(SHA256 "${ATOMIC_MILLIE_SOURCE}/tools/millie2/apple/flash/metal-profile.json" source_profile)
if(NOT bundled_profile STREQUAL source_profile)
    message(FATAL_ERROR "Millie framework and checkout have different Metal profiles")
endif()

add_library(atomic-millie-ios STATIC AtomicMillie.mm AtomicHistory.mm)
target_compile_definitions(atomic-millie-ios PRIVATE MILLIE_FLASH_VISION=1)
target_include_directories(atomic-millie-ios PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE "${ATOMIC_MILLIE_FRAMEWORK}/Headers")
target_compile_options(atomic-millie-ios PRIVATE -fobjc-arc)
target_link_libraries(atomic-millie-ios PUBLIC "${ATOMIC_MILLIE_FRAMEWORK}" "-framework Foundation")
set_target_properties(atomic-millie-ios PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED YES)

configure_file("${ATOMIC_MILLIE_SOURCE}/LICENSE" "Millie-MIT.txt" COPYONLY)
configure_file("${ATOMIC_MILLIE_SOURCE}/tools/millie2/apple/flash/backend/LICENSE" "Millie-Backend-MIT.txt" COPYONLY)
configure_file("${flash}/QWEN4-LICENSE" "Millie-Apache-2.0.txt" COPYONLY)
configure_file("${flash}/QWEN4-NOTICE" "Millie-NOTICE.txt" COPYONLY)
configure_file("${flash}/qwen4-release.json" "AtomicMillieModel.json" COPYONLY)

function(atomic_embed_millie app)
    get_target_property(resources atomic-millie-ios BINARY_DIR)
    target_link_libraries(${app} PRIVATE atomic-millie-ios)
    foreach(name IN ITEMS Millie-MIT.txt Millie-Backend-MIT.txt Millie-Apache-2.0.txt
                          Millie-NOTICE.txt AtomicMillieModel.json)
        set_source_files_properties("${resources}/${name}" PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
        target_sources(${app} PRIVATE "${resources}/${name}")
    endforeach()
    if(CMAKE_GENERATOR STREQUAL "Xcode")
        set_property(TARGET ${app} APPEND PROPERTY XCODE_EMBED_FRAMEWORKS "${ATOMIC_MILLIE_FRAMEWORK}")
        set_target_properties(${app} PROPERTIES XCODE_EMBED_FRAMEWORKS_CODE_SIGN_ON_COPY YES
                XCODE_ATTRIBUTE_LD_RUNPATH_SEARCH_PATHS "$(inherited) @executable_path/Frameworks")
    else()
        target_link_options(${app} PRIVATE "-Wl,-rpath,@executable_path/Frameworks")
        add_custom_command(TARGET ${app} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${ATOMIC_MILLIE_FRAMEWORK}"
                    "$<TARGET_BUNDLE_DIR:${app}>/Frameworks/MillieFlashRuntime.framework" VERBATIM)
    endif()
endfunction()
