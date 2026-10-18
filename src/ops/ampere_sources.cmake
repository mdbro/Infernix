# The Dense8 Flash-Next decode stage uses these existing mathematical implementations on
# Ampere as well as Blackwell. Keep Blackwell-only tensor-core routes in their original archive.
set(_stage_sources
  launcher/causal_conv1d.cu launcher/gdn_gating.cu launcher/l2norm.cu
  launcher/rmsnorm.cu launcher/rope.cu launcher/sigmoid_gate_mul.cu
  launcher/silu_and_mul.cu launcher/cast.cu
  hyper_connection/hyper_connection.cu hyper_connection/hyper_connection_mix_fused.cu
  linear_attention/gated_delta_net/recurrent.cu
  qsa/qsa.cu qsa/qsa_select.cu
  kv_cache/append/launch.cu
  projection_fp32/projection_fp32.cu
  rows/rows.cu
  offloaded_sparse_moe/cuda/moe_layer.cu
  linear/q8/q8_simt.cu linear/q8/q8_gemv.cu
  linear/q8/shapes/n12800_k2560.cu linear/q8/shapes/n13952_k2560.cu
  linear/q8/shapes/n16384_k2560.cu
  linear/q8/shapes/n2560_k2560.cu linear/q8/shapes/n1280_k2560.cu
  linear/q8/shapes/n2560_k6144.cu linear/q8/shapes/n324_k10240.cu
  linear/q8/shapes/n320_k10240.cu linear/q8/shapes/n10240_k320.cu
  linear/q8/shapes/n2560_k640.cu
  linear/bf16/shapes/n96_k2560.cu linear/bf16/bf16_general.cu
  linear_swiglu/q8/q8_linear_swiglu_stream_pair.cu)
list(TRANSFORM _stage_sources PREPEND "${CMAKE_CURRENT_LIST_DIR}/")
get_target_property(_ops_sources infernix_ops SOURCES)
foreach(_source IN LISTS _stage_sources)
  if(NOT _source IN_LIST _ops_sources)
    message(FATAL_ERROR "Stage Op is not in its owning manifest: ${_source}")
  endif()
  list(REMOVE_ITEM _ops_sources "${_source}")
endforeach()
set_property(TARGET infernix_ops PROPERTY SOURCES "${_ops_sources}")
add_library(infernix_ampere_ops OBJECT ${_stage_sources})
infernix_internal_includes(infernix_ampere_ops)
infernix_cuda_non_rdc_archive(infernix_ampere_ops)
set_target_properties(infernix_ampere_ops PROPERTIES CUDA_ARCHITECTURES "86;120a")
target_link_libraries(infernix_ampere_ops PRIVATE infernix_core)
target_sources(infernix_ops PRIVATE $<TARGET_OBJECTS:infernix_ampere_ops>)
