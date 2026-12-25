# Metal backend (architecture 6.4), included by CMakeLists.txt when the backend is METAL.
# src/metal/*.mm is Objective-C++ with ARC; src/metal/*.metal is compiled into one larch.metallib
# that is embedded in the library as the byte array larch_metallib / larch_metallib_len.

if(LARCH_EMBED_METALLIB)
  # Script mode (cmake -P): write the metallib as a C++ byte array.
  file(READ "${IN}" hex HEX)
  string(LENGTH "${hex}" hex_len)
  math(EXPR len "${hex_len} / 2")
  string(REGEX REPLACE "(..)" "0x\\1," bytes "${hex}")
  file(WRITE "${OUT}" "#include <cstddef>\n"
    "extern \"C\" const unsigned char ${SYM}[] = {${bytes}};\n"
    "extern \"C\" const std::size_t ${SYM}_len = ${len};\n")
  return()
endif()

# The macOS floor (Metal 4, architecture 6.4) when nothing sets it: standalone builds such as ctest.
# Cargo builds get it from MACOSX_DEPLOYMENT_TARGET in .cargo/config.toml, which CMake reads; keep the
# two in sync.
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(CMAKE_OSX_DEPLOYMENT_TARGET 26.0)
elseif(CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS 26.0)
  message(FATAL_ERROR "The Metal backend needs macOS 26 (Metal 4), but the deployment target is "
    "${CMAKE_OSX_DEPLOYMENT_TARGET} (MACOSX_DEPLOYMENT_TARGET in the environment overrides .cargo/config.toml).")
endif()
# Xcode 26+ ships the Metal compiler as a separate download, and Command Line Tools lack it.
execute_process(COMMAND xcrun -sdk macosx metal --version RESULT_VARIABLE metal_missing OUTPUT_QUIET ERROR_QUIET)
if(metal_missing)
  message(FATAL_ERROR "The Metal backend needs the Metal toolchain: run `xcodebuild -downloadComponent "
    "MetalToolchain` (needs Xcode), or build with LARCH_BACKEND=CPU.")
endif()

enable_language(OBJCXX)
set(METAL_PERF_SRC "${CMAKE_CURRENT_LIST_DIR}/src/metal/perf.mm")
file(GLOB METAL_MM CONFIGURE_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/src/metal/*.mm)
list(REMOVE_ITEM METAL_MM "${METAL_PERF_SRC}")
target_sources(larch_kernels PRIVATE ${METAL_MM})
set_source_files_properties(${METAL_MM} "${METAL_PERF_SRC}" PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-Wall;-Wextra;-Werror")
target_link_libraries(larch_kernels PUBLIC
  "-framework Metal" "-framework Foundation" "-framework IOKit")

file(GLOB METAL_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/src/metal/*.metal)
# MLX's NAX attention hardcodes macOS 26.2's cooperative-tensor layout (wrong output built for 26.0, M5, 11 Nov),
# so it is its own metallib for 26.2, which the backend loads only there.
set(METAL_NAX_SRC "${CMAKE_CURRENT_LIST_DIR}/src/metal/attn_full_nax.metal")
# Splash's staged expert passes use MPP's matmul2d, whose code path follows the deployment target: their own metallib
# for macOS 26.4 (Splash's floor), which the backend loads only there.
set(METAL_MPP_SRC "${CMAKE_CURRENT_LIST_DIR}/src/metal/planes_staged.metal")
list(REMOVE_ITEM METAL_SRC "${METAL_NAX_SRC}" "${METAL_MPP_SRC}")
set(nax_target ${CMAKE_OSX_DEPLOYMENT_TARGET})
if(nax_target VERSION_LESS 26.2)
  set(nax_target 26.2)
endif()
set(mpp_target ${CMAKE_OSX_DEPLOYMENT_TARGET})
if(mpp_target VERSION_LESS 26.4)
  set(mpp_target 26.4)
endif()
# planes_staged.metal's math mode: safe, as every kernel's, unless an A/B build sets relaxed or fast (Splash compiles
# its expert passes and prompt tiles without the flag, in the compiler's default mode). Its kernels compare no -inf and
# test no NaN, but only safe has passed the op tables and the llama.cpp parity check.
set(LARCH_METAL_MPP_MATH safe CACHE STRING "planes_staged.metal's -fmetal-math-mode: safe, relaxed or fast")
set_property(CACHE LARCH_METAL_MPP_MATH PROPERTY STRINGS safe relaxed fast)
if(NOT LARCH_METAL_MPP_MATH MATCHES "^(safe|relaxed|fast)$")
  message(FATAL_ERROR "LARCH_METAL_MPP_MATH must be safe, relaxed or fast, not ${LARCH_METAL_MPP_MATH}")
endif()
file(GLOB_RECURSE METAL_HDR CONFIGURE_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/src/metal/*.h)  # with the vendored mlx/
set(metal_dir "${CMAKE_CURRENT_BINARY_DIR}/metal")
set(air_files "")
foreach(src IN LISTS METAL_SRC METAL_NAX_SRC METAL_MPP_SRC)
  get_filename_component(name "${src}" NAME_WE)
  set(target ${CMAKE_OSX_DEPLOYMENT_TARGET})
  set(math safe)
  if(src STREQUAL METAL_NAX_SRC)
    set(target ${nax_target})
  elseif(src STREQUAL METAL_MPP_SRC)
    set(target ${mpp_target})
    set(math ${LARCH_METAL_MPP_MATH})
  endif()
  set(air "${metal_dir}/${name}.air")
  add_custom_command(OUTPUT "${air}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${metal_dir}"
    # safe math: the kernels compare and exp -inf (attention, top-k), which fast math assumes away.
    # ponytail: safe for every kernel but an A/B build's planes_staged.metal (LARCH_METAL_MPP_MATH). relaxed keeps
    # -inf, but its x / repeat_penalty is 1 ulp off where the op table wants bitwise; measure relaxed (with
    # precise::divide there) for mmvq and gemm in the perf loop.
    COMMAND xcrun -sdk macosx metal -O3 -std=metal4.0 -mtargetos=macos${target} -Wall -Werror
            -fmetal-math-mode=${math} -I "${CMAKE_CURRENT_LIST_DIR}/src/metal" -c "${src}" -o "${air}"
    DEPENDS "${src}" ${METAL_HDR} VERBATIM)
  if(NOT src STREQUAL METAL_NAX_SRC AND NOT src STREQUAL METAL_MPP_SRC)
    list(APPEND air_files "${air}")
  endif()
endforeach()
foreach(lib larch larch_nax larch_mpp)
  set(airs ${air_files})
  if(lib STREQUAL larch_nax)
    set(airs "${metal_dir}/attn_full_nax.air")
  elseif(lib STREQUAL larch_mpp)
    set(airs "${metal_dir}/planes_staged.air")
  endif()
  add_custom_command(OUTPUT "${metal_dir}/${lib}.metallib"
    COMMAND xcrun -sdk macosx metallib ${airs} -o "${metal_dir}/${lib}.metallib"
    DEPENDS ${airs} VERBATIM)
  add_custom_command(OUTPUT "${metal_dir}/${lib}_metallib.cpp"
    COMMAND "${CMAKE_COMMAND}" -DLARCH_EMBED_METALLIB=ON "-DIN=${metal_dir}/${lib}.metallib"
            "-DOUT=${metal_dir}/${lib}_metallib.cpp" "-DSYM=${lib}_metallib" -P "${CMAKE_CURRENT_LIST_FILE}"
    DEPENDS "${metal_dir}/${lib}.metallib" VERBATIM)
  target_sources(larch_kernels PRIVATE "${metal_dir}/${lib}_metallib.cpp")
endforeach()

# The plumbing smoke test and every op against the CPU reference, under the Metal API validation layer;
# the op comparison also under shader validation, which faults an out-of-bounds access.
if(LARCH_BUILD_TESTS)
  enable_testing()
  foreach(name smoke compare)
    add_executable(metal_${name} ${CMAKE_CURRENT_LIST_DIR}/src/metal/${name}.cpp)
    target_link_libraries(metal_${name} PRIVATE larch_kernels)
  endforeach()
  add_executable(metal_perf "${METAL_PERF_SRC}")  # manual timing tool, run under flock ~/src/gpu.lock
  target_link_libraries(metal_perf PRIVATE larch_kernels)
  add_test(NAME metal_smoke COMMAND "${CMAKE_COMMAND}" -E env
    "MTL_DEBUG_LAYER=1" "$<TARGET_FILE:metal_smoke>")
  # Keep the unforced comparison independent of the invoking shell's tensor override.
  add_test(NAME metal_compare COMMAND "${CMAKE_COMMAND}" -E env
    --unset=LARCH_METAL_TENSOR "MTL_DEBUG_LAYER=1" "MTL_SHADER_VALIDATION=1" "$<TARGET_FILE:metal_compare>")
  # The staged decode tile (metal_perf st): each format's rows at 2 to 32 rows against each row alone, across a K split
  # (4 parts) and a ragged column tile (n 80), and each row against larch_mmvq to 1e-2. 77 without Apple GPU family 10.
  add_test(NAME metal_staged COMMAND "${CMAKE_COMMAND}" -E env "MTL_DEBUG_LAYER=1" "MTL_SHADER_VALIDATION=1"
    "$<TARGET_FILE:metal_perf>" st --device 0 --format all --n 80 --k 2048 --iterations 1)
  set_tests_properties(metal_staged PROPERTIES SKIP_RETURN_CODE 77)
  # Splash's column tile on its weight planes (metal_perf pl): 5 rows in tiles of 2 and 4 (a ragged last tile), split
  # 1 and 4 ways along K, each row within 1e-2 of larch_mmvq and byte-equal to vv_pl_col_r1 on that row alone. Every
  # metal_perf test exits 77 without a Metal device (a hosted runner).
  foreach(fmt q3_k q4_k q5_k q6_k q8_0)
    foreach(case "2;1" "4;4")
      list(GET case 0 tile)
      list(GET case 1 splits)
      add_test(NAME metal_planes_${fmt}_t${tile}_s${splits} COMMAND "${CMAKE_COMMAND}" -E env "MTL_DEBUG_LAYER=1"
        "MTL_SHADER_VALIDATION=1" "$<TARGET_FILE:metal_perf>" pl --device 0 --format ${fmt} --rows 5 --n 128
        --k 2048 --iterations 1 --tile ${tile} --splits ${splits})
      set_tests_properties(metal_planes_${fmt}_t${tile}_s${splits} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
  endforeach()
  # Splash's expert column path (metal_perf pl-id): 5 rows of 3 routes over 4 experts (so tiles share an expert and
  # one is ragged), against larch_fused_moe_gate_up and the weighted larch_mmvq_id, and each row alone.
  foreach(case "q4_k;q6_k;2;1" "q3_k;q4_k;4;2" "q5_k;q8_0;8;1")
    list(GET case 0 gate)
    list(GET case 1 down)
    list(GET case 2 tile)
    list(GET case 3 parts)
    add_test(NAME metal_planes_moe_${gate}_${down}_t${tile}_p${parts} COMMAND "${CMAKE_COMMAND}" -E env
      "MTL_DEBUG_LAYER=1" "MTL_SHADER_VALIDATION=1" "$<TARGET_FILE:metal_perf>" pl-id --device 0 --gate ${gate}
      --down ${down} --experts 4 --rows 5 --slots 3 --n 256 --k 512 --iterations 1 --tile ${tile}
      --partitions ${parts})
    set_tests_properties(metal_planes_moe_${gate}_${down}_t${tile}_p${parts} PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
  # Splash's staged expert passes (metal_perf pl-id --path planes|native) on --pool 0 routes: 4 experts of 3 or 4
  # routes (a ragged staged tile each) and 48 of 3 or 2 (staged tiles and column tiles). 77 before macOS 26.4.
  foreach(path planes native)
    foreach(pair "q3_k;q4_k" "q4_k;q6_k" "q5_k;q8_0")
      list(GET pair 0 gate)
      list(GET pair 1 down)
      foreach(shape "4;5;3" "48;16;8")
        list(GET shape 0 experts)
        list(GET shape 1 rows)
        list(GET shape 2 slots)
        foreach(parts 1)
          set(name metal_planes_moe_${path}_${gate}_${down}_e${experts}_p${parts})
          add_test(NAME ${name} COMMAND "${CMAKE_COMMAND}" -E env "MTL_DEBUG_LAYER=1" "MTL_SHADER_VALIDATION=1"
            "$<TARGET_FILE:metal_perf>" pl-id --device 0 --path ${path} --gate ${gate} --down ${down} --experts
            ${experts} --rows ${rows} --slots ${slots} --pool 0 --n 256 --k 512 --iterations 1 --partitions ${parts})
          set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
      endforeach()
    endforeach()
  endforeach()
  # The staged gate/up reading x's rows in place (LARCH_METAL_MOE_IN_PLACE, metal_perf pl-id --in-place 1), its
  # activation byte-equal to the gathered pass's: 5 rows on 8-row tiles over 4 experts (staged tiles of 3 and 4
  # routes), 12 rows on the m16 passes over 32 experts (staged tiles of 3) and over 48 (column tiles of 2). Each shape
  # averages fewer than MOE_GROUP_PAIRS (4) routes an expert, where pl-id's reference, today's fused_moe_gate_up, runs
  # (at 4 or more it refuses the call: "not one per-pair format").
  foreach(shape "4;5;3;8" "32;12;8;16" "48;12;8;16")
    list(GET shape 0 experts)
    list(GET shape 1 rows)
    list(GET shape 2 slots)
    list(GET shape 3 tile)
    set(name metal_planes_moe_in_place_e${experts}_r${rows})
    add_test(NAME ${name} COMMAND "${CMAKE_COMMAND}" -E env "MTL_DEBUG_LAYER=1" "MTL_SHADER_VALIDATION=1"
      "$<TARGET_FILE:metal_perf>" pl-id --device 0 --path planes --gate q3_k --down q4_k --experts ${experts} --rows
      ${rows} --slots ${slots} --pool 0 --n 256 --k 512 --iterations 1 --tile ${tile} --in-place 1)
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
  # The staged passes on grids of their live tiles alone (metal_perf pl-id --exact 1, LARCH_METAL_MOE_EXACT_GRID's
  # launch), against the same references: staged tiles of 3 and 4 routes over 4 experts (at most 4 tiles of a 15-tile
  # grid), and 48 experts' staged and column tiles at 16 rows (about 48 of a 128-tile grid).
  foreach(shape "4;5;3" "48;16;8")
    list(GET shape 0 experts)
    list(GET shape 1 rows)
    list(GET shape 2 slots)
    set(name metal_planes_moe_exact_e${experts})
    add_test(NAME ${name} COMMAND "${CMAKE_COMMAND}" -E env "MTL_DEBUG_LAYER=1" "MTL_SHADER_VALIDATION=1"
      "$<TARGET_FILE:metal_perf>" pl-id --device 0 --path planes --gate q3_k --down q4_k --experts ${experts} --rows
      ${rows} --slots ${slots} --pool 0 --n 256 --k 512 --iterations 1 --exact 1)
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
  # ops on the plain 64 x 32 Q3_K expert tile, which the default's register-prefetch tile replaces.
  add_test(NAME ops_moe_plain_tile COMMAND "${CMAKE_COMMAND}" -E env "LARCH_METAL_MOE_PREFETCH=0" "$<TARGET_FILE:ops>")
  # ops with Splash's staged expert passes from 2 rows (LARCH_METAL_MOE_STAGED_ROWS, default 0): mmvq_id's 7-row
  # qwen3moe cases (Q4_K gate/up, k 2048; Q6_K weighted down, k 768) and 8-row hybrid cases (Q3_K and Q4_K, down at
  # k 512: 2 K partitions) against the CPU reference. Before macOS 26.4 or Apple GPU family 10 today's kernels run them.
  add_test(NAME ops_moe_staged COMMAND "${CMAKE_COMMAND}" -E env "LARCH_METAL_MOE_STAGED_ROWS=2" "$<TARGET_FILE:ops>")
  # planes_moe (LARCH_METAL_EXPERT_PLANES's experts against the GGUF rows at 1, 2, 8, 16 and 200 rows) again under the
  # API and shader validation layers, which fault an out-of-bounds plane read. 77 before macOS 26.4.
  add_test(NAME metal_planes_moe_ops COMMAND "${CMAKE_COMMAND}" -E env "LARCH_METAL_EXPERT_PLANES=1" "MTL_DEBUG_LAYER=1"
    "MTL_SHADER_VALIDATION=1" "$<TARGET_FILE:planes_moe>")
  set_tests_properties(metal_planes_moe_ops PROPERTIES SKIP_RETURN_CODE 77)
  # planes_dense (LARCH_METAL_DENSE_PLANES's dense projections against the CPU reference) under the same layers.
  add_test(NAME metal_planes_dense_ops COMMAND "${CMAKE_COMMAND}" -E env "LARCH_METAL_DENSE_PLANES=1" "MTL_DEBUG_LAYER=1"
    "MTL_SHADER_VALIDATION=1" "$<TARGET_FILE:planes_dense>")
  set_tests_properties(metal_planes_dense_ops PROPERTIES SKIP_RETURN_CODE 77)
  # planes_dense on the live-row prefill tile (LARCH_METAL_PF_WHOLE=0, the A/B path), which also takes 17 rows.
  add_test(NAME metal_planes_dense_live COMMAND "${CMAKE_COMMAND}" -E env "LARCH_METAL_DENSE_PLANES=1"
    "LARCH_METAL_PF_WHOLE=0" "MTL_DEBUG_LAYER=1" "MTL_SHADER_VALIDATION=1" "$<TARGET_FILE:planes_dense>")
  set_tests_properties(metal_planes_dense_live PROPERTIES SKIP_RETURN_CODE 77)
  # planes_moe on LARCH_METAL_PL_TILE_ROWS's forced tiles: 8 rows at every call (the rule before) and 64 (an M5 Pro's
  # long prompt chunks', which the rule picks nowhere else). Its default run takes 32-row tiles at 8 and 200 rows (16
  # experts) and 16 at 16 rows.
  foreach(tile_rows 8 64)
    add_test(NAME metal_planes_moe_tile${tile_rows} COMMAND "${CMAKE_COMMAND}" -E env "LARCH_METAL_EXPERT_PLANES=1"
      "LARCH_METAL_PL_TILE_ROWS=${tile_rows}" "$<TARGET_FILE:planes_moe>")
    set_tests_properties(metal_planes_moe_tile${tile_rows} PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
  # planes_moe with the staged passes launched from the grids their grouping writes (LARCH_METAL_MOE_EXACT_GRID:
  # indirect dispatches over the live tiles, the shared expert's tiles first), alone and with the in-place gate/up
  # (LARCH_METAL_MOE_IN_PLACE), under the API and shader validation layers, which fault an out-of-bounds read.
  foreach(mode "exact;0" "exact_in_place;1")
    list(GET mode 0 tag)
    list(GET mode 1 in_place)
    add_test(NAME metal_planes_moe_ops_${tag} COMMAND "${CMAKE_COMMAND}" -E env "LARCH_METAL_EXPERT_PLANES=1"
      "LARCH_METAL_MOE_EXACT_GRID=1" "LARCH_METAL_MOE_IN_PLACE=${in_place}" "MTL_DEBUG_LAYER=1"
      "MTL_SHADER_VALIDATION=1" "$<TARGET_FILE:planes_moe>")
    set_tests_properties(metal_planes_moe_ops_${tag} PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
  # The next two run the whole ops suite under shader validation from macOS 27 only. On macOS 26 (an M5 Pro on
  # 26.5.1) validation hangs the GPU in vv_mmvq_id1 at 16,384 to 32,768 threadgroups, intermittently and with no
  # validation error, and the hang stalled WindowServer and panicked the Mac. The same cases pass without
  # validation there and pass with it on macOS 27. Below 27 the two run their variants against the reference
  # without validation. shortcut: decided from the configuring Mac; drop it when macOS 26 support ends.
  execute_process(COMMAND sw_vers -productVersion OUTPUT_VARIABLE macos_version OUTPUT_STRIP_TRAILING_WHITESPACE)
  set(ops_validation "MTL_SHADER_VALIDATION=1")
  if(macos_version VERSION_LESS 27)
    set(ops_validation "")
    message(STATUS "macOS ${macos_version}: ops_splash_prefill and ops_gdn_chunk run without shader validation, "
      "which hangs the GPU before macOS 27")
  endif()
  # ops on Splash's prefill tile (LARCH_METAL_PREFILL_TILE, off by default), under shader validation from
  # macOS 27.
  add_test(NAME ops_splash_prefill COMMAND "${CMAKE_COMMAND}" -E env "LARCH_METAL_PREFILL_TILE=1"
    ${ops_validation} "$<TARGET_FILE:ops>")
  # ops on vv_gdn_chunk (LARCH_METAL_GDN_SCAN=0; Splash's scan runs by default) and the row-parallel conv
  # (LARCH_METAL_GDN_CONV_ROWS=1, off by default, with LARCH_METAL_GDN_CONV_BLOCKS=0, which would take precedence),
  # under shader validation from macOS 27.
  add_test(NAME ops_gdn_chunk COMMAND "${CMAKE_COMMAND}" -E env "LARCH_METAL_GDN_SCAN=0" "LARCH_METAL_GDN_CONV_ROWS=1"
    "LARCH_METAL_GDN_CONV_BLOCKS=0" ${ops_validation} "$<TARGET_FILE:ops>")
  # ops on the earlier prompt-step GDN kernels, vv_gdn_conv and vv_gdn_scan128 (LARCH_METAL_GDN_CONV_BLOCKS=0,
  # LARCH_METAL_GDN_SCAN_V2=0; vv_gdn_conv_blocks and vv_gdn_scan2_128 run by default), against the reference.
  add_test(NAME ops_gdn_v1 COMMAND "${CMAKE_COMMAND}" -E env "LARCH_METAL_GDN_CONV_BLOCKS=0" "LARCH_METAL_GDN_SCAN_V2=0"
    "$<TARGET_FILE:ops>")
  # attention with prompt chunks over q8_0 pages decoded to an f16 layer first (LARCH_METAL_ATTN_NAX_Q8=0,
  # vv_kv_decode_q8 into kv16_scratch; by default vv_attn_paged_nax*_q8 reads them in place), against the reference
  # (check_prefill_q8), under shader validation.
  add_test(NAME attention_kv16 COMMAND "${CMAKE_COMMAND}" -E env "LARCH_METAL_ATTN_NAX_Q8=0" "MTL_SHADER_VALIDATION=1"
    "$<TARGET_FILE:attention>")
  # attention, failing when larch_attn's span kernels refuse (LARCH_TEST_SPAN=1): they load only where they build, and
  # without them the backend quietly takes slower ones. From the M5 on: M1 to M4 and a VM's GPU have no tensor API.
  execute_process(COMMAND sysctl -n machdep.cpu.brand_string OUTPUT_VARIABLE mac_chip OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(mac_chip MATCHES "^Apple M" AND NOT mac_chip MATCHES "^Apple M[1-4]( |$)|Virtual")
    add_test(NAME attention_span COMMAND "${CMAKE_COMMAND}" -E env "LARCH_TEST_SPAN=1" "$<TARGET_FILE:attention>")
  endif()

  # Separate directory scopes deliberately retain the existing exact test name, so CI's Metal exclusion
  # continues to cover all four GPU comparisons while each forced process receives its real environment.
  # TENSOR=0 runs the simdgroup-matrix kernels; SIMD_KERNELS=0 too keeps the paths a GPU falls back to when they
  # fail to build: dequant + vv_gemm, mmvq_id_grouped and vv_attn prefill.
  set(LARCH_METAL_TENSOR_TEST_VALUE 0)
  add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/src/metal" "${CMAKE_CURRENT_BINARY_DIR}/metal-compare-simd")
  set(LARCH_METAL_SIMD_KERNELS_TEST_VALUE 0)
  add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/src/metal" "${CMAKE_CURRENT_BINARY_DIR}/metal-compare-plain")
  unset(LARCH_METAL_SIMD_KERNELS_TEST_VALUE)
  set(LARCH_METAL_TENSOR_TEST_VALUE 1)
  add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/src/metal" "${CMAKE_CURRENT_BINARY_DIR}/metal-compare-tensor")
  # The deferred dequant's gemm on Splash's prefill tile.
  set(LARCH_METAL_SPLASH_PREFILL_TEST_VALUE 1)
  add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/src/metal" "${CMAKE_CURRENT_BINARY_DIR}/metal-compare-splash-prefill")
  unset(LARCH_METAL_SPLASH_PREFILL_TEST_VALUE)
  # gdn's prefill cases on vv_gdn_chunk (LARCH_METAL_GDN_SCAN=0) and gdn_conv's on the row-parallel kernels
  # (LARCH_METAL_GDN_CONV_ROWS=1, LARCH_METAL_GDN_CONV_BLOCKS=0); the other directories run the defaults, Splash's
  # scan as vv_gdn_scan2_128 and vv_gdn_conv_blocks.
  set(LARCH_METAL_GDN_SCAN_TEST_VALUE 0)
  set(LARCH_METAL_GDN_CONV_ROWS_TEST_VALUE 1)
  set(LARCH_METAL_GDN_CONV_BLOCKS_TEST_VALUE 0)
  add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/src/metal" "${CMAKE_CURRENT_BINARY_DIR}/metal-compare-gdn-chunk")
  unset(LARCH_METAL_GDN_CONV_BLOCKS_TEST_VALUE)
  unset(LARCH_METAL_GDN_CONV_ROWS_TEST_VALUE)
  unset(LARCH_METAL_GDN_SCAN_TEST_VALUE)
  unset(LARCH_METAL_TENSOR_TEST_VALUE)
endif()
