#pragma once

#include "llama.h"

// Internal to the Android reference app. The device applies only to expert projections.
llama_context * llama_android_init(llama_model * model, llama_context_params params, ggml_backend_dev_t device, bool overlap);
