# Build-time only. Keep the training artifact byte-for-byte in the R2 worker.
file(SHA256 "${HEAD}" digest)
if(NOT digest STREQUAL "51099edbbc49fbd45a42d97e454cc13f24029b0522512a9fa095a9031c6493ad")
  message(FATAL_ERROR "Unexpected DS41 RL40 weights: ${digest}")
endif()
file(READ "${HEAD}" data HEX)
# Bound generated line lengths on MSVC.
string(REGEX REPLACE "(................................)" "\\1\n" data "${data}")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," data "${data}")
file(WRITE "${OUT}" "${data}")
