# Adapted from PolyStrata 69f80359c2ce and 1385941bbaf7. Report the upstream
# candidate only. A single frame does not bound nested calls or JIT code.
cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED INPUT OR NOT EXISTS "${INPUT}")
  message(FATAL_ERROR "Pass -DINPUT=<linked strata-poly executable>")
endif()
find_program(CUOBJDUMP NAMES cuobjdump HINTS "${TOOLKIT_BIN}" REQUIRED)
execute_process(
  COMMAND "${CUOBJDUMP}" --dump-resource-usage "${INPUT}"
  RESULT_VARIABLE result OUTPUT_VARIABLE usage ERROR_VARIABLE diag)
if(NOT result STREQUAL "0")
  message(FATAL_ERROR "cuobjdump failed for ${INPUT} (${result}): ${diag}")
endif()

string(REGEX MATCHALL "STACK:[ \t]*[0-9]+" frames "${usage}")
list(LENGTH frames count)
if(NOT count)
  message(FATAL_ERROR "cuobjdump reported no STACK entries for ${INPUT}")
endif()
set(maximum 0)
foreach(frame IN LISTS frames)
  string(REGEX REPLACE "^STACK:[ \t]*" "" bytes "${frame}")
  if(bytes GREATER maximum)
    set(maximum ${bytes})
  endif()
endforeach()
if(maximum GREATER 0)
  math(EXPR candidate "((${maximum} + 15) / 16) * 16")
else()
  # Upstream uses 256 B when every reported frame is zero.
  set(candidate 256)
endif()
message(STATUS "strata-poly: ${count} CUDA stack entries, maximum ${maximum} B, upstream candidate ${candidate} B/thread (report only)")
