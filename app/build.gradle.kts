// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}


android {
    namespace = "dev.kryvanta.trilith"
    compileSdk = 35
    ndkVersion = "29.0.14206865"

    defaultConfig {
        applicationId = "dev.kryvanta.trilith"
        minSdk = 29
        targetSdk = 35
        versionCode = (project.findProperty("versionCode") as String?)?.toIntOrNull() ?: 1
        versionName = (project.findProperty("versionName") as String?) ?: "0.3.0"
        // The engine's JIT translates arm64 guest code to arm64 host code: nothing else can run it.
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild {
            cmake { arguments += listOf("-DANDROID_STL=c++_static") }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    signingConfigs {
        val ksPath = System.getenv("KEYSTORE_FILE")
        if (!ksPath.isNullOrBlank()) {
            create("release") {
                storeFile = file(ksPath)
                storePassword = System.getenv("KEYSTORE_PASSWORD")
                keyAlias = System.getenv("KEY_ALIAS")
                keyPassword = System.getenv("KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("release")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures {
        aidl = true
        buildConfig = true
    }
    // The experimental GPU: -Preims=<dir> packs reims-vgpu's Android libraries (<dir>/jni/arm64-v8a: the library,
    // its compile helper, Turnip, iDroid's Vulkan shim and its hooks) and Ambrosia's firmware and bundle
    // (<dir>/assets/ambrosia), and extracts native libraries to files, which the shim's driver loading and the
    // helper's exec need (reims_setup in trilith_jni.c). Without it the app offers no experimental GPU.
    (project.findProperty("reims") as String?)?.let { dir ->
        sourceSets["main"].jniLibs.srcDir("$dir/jni")
        sourceSets["main"].assets.srcDir("$dir/assets")
        packaging.jniLibs.useLegacyPackaging = true
    }
}

kotlin {
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

dependencies {
    implementation("dev.rikka.shizuku:api:13.1.5")
    implementation("dev.rikka.shizuku:provider:13.1.5")
}
