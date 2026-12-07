plugins { alias(libs.plugins.android.application) }

android {
    namespace = "com.atomicengine.qwen4"
    compileSdk = 36
    buildToolsVersion = "36.0.0"
    ndkVersion = "28.2.13676358"
    defaultConfig {
        applicationId = "com.atomicengine.qwen4"
        versionCode = 1
        versionName = "0.1"
        minSdk = 33
        targetSdk = 36
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild.cmake {
            arguments += listOf("-DANDROID_STL=c++_static", "-DCMAKE_BUILD_TYPE=Release",
                "-DQWEN_DOTPROD=" + providers.gradleProperty("qwenDotProd").orElse("OFF").get(),
                "-DVulkan_INCLUDE_DIR=" + providers.environmentVariable("VULKAN_HEADERS").orNull,
                "-DSPIRV-Headers_DIR=" + providers.environmentVariable("SPIRV_HEADERS_DIR").orNull,
                "-DVulkan_GLSLC_EXECUTABLE=" + providers.environmentVariable("GLSLC").orNull)
            targets += "qwen4chat"
        }
    }
    externalNativeBuild.cmake {
        path = file("CMakeLists.txt")
        version = "3.31.6"
    }
}
