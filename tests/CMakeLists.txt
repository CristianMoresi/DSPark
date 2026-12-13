# DSPark test suite
#
#   cmake -S . -B build -DDSPARK_BUILD_TESTS=ON
#   cmake --build build
#   ctest --test-dir build --output-on-failure
#
# Seven targets:
#   dspark_tests            the ordinary test suite (zero dependencies)
#   dspark_alloc_failure    allocation-failure injection, deliberately apart
#   dspark_reverb_publication fixed-operation ownership/publication contract
#   dspark_standalone       compile gate: umbrella header alone, float + double
#   dspark_smoke            every effect at defaults, checked for NaN/Inf/runaway
#   dspark_offline_chain    compiling/running complete-source composition example
#   dspark_stereo_mix       real-time parallel mixing with measured alignment

# Assertions must survive an optimised build. A number of cases exercise the
# debug-time contracts of the framework (bounds, ranges, preconditions), so
# NDEBUG is stripped from the optimised configurations here: the suite is built
# with optimisations for speed, not to switch off its own checks. These are
# directory-scoped copies of the cache variables, so nothing outside tests/ is
# affected.
foreach(config RELEASE RELWITHDEBINFO MINSIZEREL)
    string(REPLACE "/DNDEBUG" "" CMAKE_CXX_FLAGS_${config} "${CMAKE_CXX_FLAGS_${config}}")
    string(REPLACE "-DNDEBUG" "" CMAKE_CXX_FLAGS_${config} "${CMAKE_CXX_FLAGS_${config}}")
endforeach()

add_executable(dspark_tests
    main.cpp
    TestAnalogAudit.cpp
    TestAnalysis.cpp
    TestAudioInterval.cpp
    TestCoreFilters.cpp
    TestCoreFoundation.cpp
    TestCoreGenerators.cpp
    TestCoreSpectral.cpp
    TestCoreUtilities.cpp
    TestCoreRegressions.cpp
    TestEffectsAdvanced.cpp
    TestReverbPrecision.cpp
    TestEffectsDynamics.cpp
    TestEffectsModulation.cpp
    TestEffectsStereo.cpp
    TestStereoGenerator.cpp
    TestSynth.cpp
    TestEffectsTone.cpp
    TestIO.cpp
    TestIntegration.cpp
    TestMusic.cpp
    TestBeat.cpp
    TestKey.cpp
    TestLoudnessNormalizer.cpp
    TestOfflineLeveler.cpp
    TestOfflinePeak.cpp
    TestOfflinePunch.cpp
    TestOfflineProduct.cpp
    TestOfflineGainRender.cpp
    TestOfflineTransient.cpp
    TestOfflineTempo.cpp
    TestOfflineBeat.cpp
    TestOfflineClip.cpp
    TestOfflineStereo.cpp
    TestOnset.cpp
    TestSpectralFreeze.cpp
    TestLoopFinder.cpp
    TestPitchCorrector.cpp
    TestQualityAudit.cpp
    TestState.cpp
    TestToneDoubleState.cpp
    TestToneRegressions.cpp)

add_executable(dspark_standalone standalone_compile_test.cpp)
add_executable(dspark_smoke      functional_smoke_test.cpp)
add_executable(dspark_offline_chain ../examples/offline_chain.cpp)
add_executable(dspark_stereo_mix ../examples/stereo_mix.cpp)

target_compile_definitions(dspark_tests PRIVATE
    DSPARK_TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")

# Allocation-failure injection is a separate executable, not one more source
# file of dspark_tests. Its translation unit defines replacement operator
# new/delete, and those are program-wide: every allocation in whatever binary
# they are linked into goes through malloc/free, which leaves AddressSanitizer
# with matched malloc/free pairs and nothing to check, so its
# alloc-dealloc-mismatch / new-delete-type-mismatch class stops firing for every
# case in that binary. Keeping it in its own target confines the replacement to
# the one case that needs it and leaves the suite with full sanitizer coverage.
# It reuses main.cpp: the harness registry is per-binary.
add_executable(dspark_alloc_failure main.cpp TestAllocFailure.cpp)
add_executable(dspark_reverb_publication TestReverbPublication.cpp)
# Deterministically reach the real generation-exhaustion/no-capacity path in
# four publications; the production default remains the full 27-bit range.
target_compile_definitions(dspark_reverb_publication PRIVATE
                           DSPARK_REVERB_TEST_GENERATION_MAX=1)

set(dspark_test_targets dspark_tests dspark_alloc_failure
                        dspark_reverb_publication dspark_standalone dspark_smoke
                        dspark_offline_chain dspark_stereo_mix)

foreach(target IN LISTS dspark_test_targets)
    target_link_libraries(${target} PRIVATE dspark::dspark)

    if(MSVC)
        # /wd4324: benign "structure was padded due to alignment specifier" on
        # the deliberately 32-byte-aligned coefficient structs.
        # /bigobj:  the heavier translation units exceed the default section
        #           limit once the templates are instantiated at -O2.
        target_compile_options(${target} PRIVATE /W4 /WX /wd4324 /bigobj)
    else()
        target_compile_options(${target} PRIVATE
                               -Wall -Wextra -Wpedantic -Werror)
    endif()
endforeach()

add_test(NAME suite         COMMAND dspark_tests
         WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME minblep_first_use COMMAND dspark_tests --prefix MinBlepTable_first_use_has_a_finite_DC_response)
add_test(NAME alloc_failure COMMAND dspark_alloc_failure)
add_test(NAME reverb_publication COMMAND dspark_reverb_publication)
add_test(NAME smoke         COMMAND dspark_smoke)
add_test(NAME standalone    COMMAND dspark_standalone)
add_test(NAME offline_chain COMMAND dspark_offline_chain)
add_test(NAME stereo_mix COMMAND dspark_stereo_mix)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME dependent_comparisons
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tools/check_dependent_comparisons.py
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
add_test(NAME dependent_comparisons_self_test
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tools/check_dependent_comparisons.py --self-test
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
add_test(NAME public_text_policy
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tools/check_public_text.py
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
add_test(NAME public_text_policy_self_test
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tools/check_public_text.py --self-test
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
add_test(NAME global_product_corrections
    COMMAND ${Python3_EXECUTABLE} -B
            ${PROJECT_SOURCE_DIR}/tools/verify_global_validation_contract.py
            --ctest
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
add_test(NAME generated_docs_self_test
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tools/check_generated_docs.py --self-test
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_test(NAME header_missing_include_control
        COMMAND ${Python3_EXECUTABLE}
                ${PROJECT_SOURCE_DIR}/tools/check_header_self_sufficiency.py
                --self-test-negative-control
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    add_test(NAME header_self_sufficiency
        COMMAND ${Python3_EXECUTABLE}
                ${PROJECT_SOURCE_DIR}/tools/check_header_self_sufficiency.py
                --compiler ${CMAKE_CXX_COMPILER}
                --std c++20 --warnings-as-errors
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
endif()
