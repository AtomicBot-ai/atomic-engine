pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        mavenCentral()
        google()
    }
}

rootProject.name = "AiChat"
// The reference apps use different NDKs. Configure only the requested one.
if (providers.gradleProperty("qwen4").isPresent) {
    include(":qwen4")
} else {
    include(":app")
    include(":lib")
}
