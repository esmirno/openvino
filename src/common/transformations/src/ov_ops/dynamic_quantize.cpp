// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ov_ops/dynamic_quantize.hpp"

#include <algorithm>
#include <cmath>

#include "itt.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/runtime/tensor.hpp"
#include "openvino/util/math_util.hpp"

namespace ov {
namespace op {
namespace internal {

DynamicQuantize::DynamicQuantize(const Output<Node>& data, const Attributes& attrs) : Op({data}), m_attrs(attrs) {
    if (m_attrs.scales_zp_output_order.empty()) {
        m_attrs.scales_zp_output_order.resize(data.get_partial_shape().size());
        std::iota(m_attrs.scales_zp_output_order.begin(), m_attrs.scales_zp_output_order.end(), 0);
    }

    OPENVINO_ASSERT(data.get_partial_shape().rank() == m_attrs.group_sizes.size(),
                    "DQ input rank should be same as the rank of group_size ",
                    data.get_tensor_ptr()->get_partial_shape().rank(),
                    " / ",
                    m_attrs.group_sizes.size());

    OPENVINO_ASSERT(data.get_partial_shape().size() == m_attrs.scales_zp_output_order.size(),
                    "DQ input rank should be same as the rank of scales and zero points output order)");

    size_t outputs_number = 2;
    if (m_attrs.quantization_type == QuantizationType::Asymmetric &&
        m_attrs.output_storage_type == OutputStorageType::Planar)
        outputs_number++;
    if (m_attrs.precomputed_reduction) {
        outputs_number++;
    }

    OPENVINO_ASSERT(
        (m_attrs.output_storage_type == OutputStorageType::Planar) ||
            (m_attrs.quantization_type == QuantizationType::Asymmetric && m_attrs.scale_dt == m_attrs.zp_dt),
        "Scales and Zero Points should have the same data type to be stored in the single buffer");

    set_output_size(outputs_number);
    validate_and_infer_types();
}

void DynamicQuantize::validate_and_infer_types() {
    std::vector<ov::PartialShape> input_shapes = {get_input_partial_shape(0)};

    auto out_shapes = shape_infer(this, input_shapes);
    int output_idx = 0;
    set_output_type(output_idx, m_attrs.quantization_dt, out_shapes[output_idx]);
    output_idx++;
    set_output_type(output_idx, m_attrs.scale_dt, out_shapes[output_idx]);

    if (m_attrs.quantization_type == QuantizationType::Asymmetric &&
        m_attrs.output_storage_type == OutputStorageType::Planar) {
        output_idx++;
        set_output_type(output_idx, m_attrs.zp_dt, out_shapes[output_idx]);
    }

    if (m_attrs.precomputed_reduction) {
        output_idx++;
        set_output_type(output_idx, m_attrs.precomputed_reduction_dt, out_shapes[output_idx]);
    }
}

std::shared_ptr<Node> DynamicQuantize::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);
    return std::make_shared<DynamicQuantize>(new_args.at(0), m_attrs);
}

std::vector<ov::PartialShape> DynamicQuantize::shape_infer(const DynamicQuantize* op,
                                                           const std::vector<ov::PartialShape>& input_shapes) {
    std::vector<ov::PartialShape> out_shapes;
    out_shapes.push_back(input_shapes[0]);

    auto scale_shape = input_shapes[0];
    const auto& group_sizes = op->m_attrs.group_sizes;
    OPENVINO_ASSERT(scale_shape.size() == group_sizes.size(),
                    "Scale_shape and group_size are supposed to have same rank: ",
                    scale_shape.size(),
                    " / ",
                    group_sizes.size());
    for (size_t i = 0; i < scale_shape.size(); i++) {
        if (scale_shape[i].is_dynamic() || scale_shape[i] == 0)
            continue;

        if (group_sizes[i] == UINT64_MAX) {
            scale_shape[i] = 1;
        } else {
            scale_shape[i] = ov::util::ceil_div(scale_shape[i].get_length(), static_cast<int64_t>(group_sizes[i]));
        }
    }
    out_shapes.push_back(scale_shape);

    // Add zero points shape, same as the scales
    if (op->m_attrs.quantization_type == QuantizationType::Asymmetric &&
        op->m_attrs.output_storage_type == OutputStorageType::Planar)
        out_shapes.push_back(scale_shape);

    if (op->m_attrs.precomputed_reduction) {
        // precomputed_reduction shape is identical to scale_shape
        out_shapes.push_back(scale_shape);
    }

    auto transpose_shape = [](const ov::PartialShape& shape, const std::vector<uint64_t>& scales_zp_output_order) {
        auto transposed_shape = shape;
        for (size_t i = 0; i < scales_zp_output_order.size(); i++) {
            OPENVINO_ASSERT(scales_zp_output_order[i] < transposed_shape.size());
            transposed_shape[i] = shape[scales_zp_output_order[i]];
        }

        return transposed_shape;
    };

    // Transpose scales and zero points shapes
    const auto& scales_zp_output_order = op->m_attrs.scales_zp_output_order;
    for (size_t i = 1; i < out_shapes.size(); i++) {
        out_shapes[i] = transpose_shape(out_shapes[i], scales_zp_output_order);
    }

    if (op->m_attrs.quantization_type == QuantizationType::Asymmetric &&
        op->m_attrs.output_storage_type != OutputStorageType::Planar) {
        // Currently scales and zero points are supposed to be combined over the last dimension only
        const auto combine_axis = scales_zp_output_order.empty() ? out_shapes[1].size() - 1
                                                                 : scales_zp_output_order[out_shapes[1].size() - 1];
        OPENVINO_ASSERT(group_sizes[combine_axis] != 1);

        out_shapes[1][combine_axis] *= 2;  // [scale, zero_point] pairs
    }

    return out_shapes;
}

bool DynamicQuantize::visit_attributes(AttributeVisitor& visitor) {
    INTERNAL_OP_SCOPE(internal_DynamicQuantize_visit_attributes);
    visitor.on_attribute("quantization_type", m_attrs.quantization_type);
    visitor.on_attribute("quantization_dt", m_attrs.quantization_dt);
    visitor.on_attribute("scale_dt", m_attrs.scale_dt);
    visitor.on_attribute("zp_dt", m_attrs.zp_dt);
    visitor.on_attribute("precomputed_reduction_dt", m_attrs.precomputed_reduction_dt);
    visitor.on_attribute("precomputed_reduction", m_attrs.precomputed_reduction);
    visitor.on_attribute("group_sizes", m_attrs.group_sizes);
    visitor.on_attribute("scales_zp_output_order", m_attrs.scales_zp_output_order);
    visitor.on_attribute("output_storage_type", m_attrs.output_storage_type);
    return true;
}

namespace {

bool is_one_of(const element::Type& type, std::initializer_list<element::Type> types) {
    return std::find(types.begin(), types.end(), type) != types.end();
}

float read_float(const ov::Tensor& t, size_t i) {
    switch (t.get_element_type()) {
    case element::f32:
        return t.data<const float>()[i];
    case element::f16:
        return static_cast<float>(t.data<const ov::float16>()[i]);
    case element::bf16:
        return static_cast<float>(t.data<const ov::bfloat16>()[i]);
    default:
        OPENVINO_THROW("DynamicQuantize::evaluate: unsupported element type ", t.get_element_type());
    }
}

void write_value(ov::Tensor& t, size_t i, float v) {
    switch (t.get_element_type()) {
    case element::f32:
        t.data<float>()[i] = v;
        break;
    case element::f16:
        t.data<ov::float16>()[i] = ov::float16(v);
        break;
    case element::i8:
        t.data<int8_t>()[i] = static_cast<int8_t>(v);
        break;
    case element::u8:
        t.data<uint8_t>()[i] = static_cast<uint8_t>(v);
        break;
    default:
        OPENVINO_THROW("DynamicQuantize::evaluate: unsupported element type ", t.get_element_type());
    }
}

}  // namespace

bool DynamicQuantize::has_evaluate() const {
    INTERNAL_OP_SCOPE(internal_DynamicQuantize_has_evaluate);
    if (m_attrs.output_storage_type != OutputStorageType::Planar || m_attrs.precomputed_reduction) {
        return false;
    }
    for (size_t i = 0; i < m_attrs.scales_zp_output_order.size(); ++i) {
        if (m_attrs.scales_zp_output_order[i] != i) {
            return false;
        }
    }
    if (!is_one_of(get_input_element_type(0), {element::f32, element::f16, element::bf16}) ||
        !is_one_of(m_attrs.quantization_dt, {element::i8, element::u8}) ||
        !is_one_of(m_attrs.scale_dt, {element::f32, element::f16})) {
        return false;
    }
    return m_attrs.quantization_type == QuantizationType::Symmetric ||
           is_one_of(m_attrs.zp_dt, {element::i8, element::u8, element::f32, element::f16});
}

// Reference implementation, dequantization is x' = (q - zp) * scale:
//   Asymmetric: lo = min(x, 0), hi = max(x, 0), scale = (hi - lo) / (q_max - q_min),
//               zp = round(q_min - lo / scale), q = clamp(round(x / scale) + zp, q_min, q_max).
//               The range contains 0 so the zero-point always fits the integer range.
//   Symmetric:  scale = max(|x|) / q_max, q = clamp(round(x / scale), -q_max, q_max).
// q_min / q_max is the whole range of quantization_dt. A group with a zero range gets scale 1.
bool DynamicQuantize::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    INTERNAL_OP_SCOPE(internal_DynamicQuantize_evaluate);
    OPENVINO_ASSERT(has_evaluate(), "DynamicQuantize::evaluate: unsupported configuration");

    const auto& input = inputs[0];
    const auto& in_shape = input.get_shape();
    const auto out_shapes = shape_infer(this, {ov::PartialShape(in_shape)});
    for (size_t i = 0; i < outputs.size(); ++i) {
        outputs[i].set_shape(out_shapes[i].to_shape());
    }

    const bool asym = m_attrs.quantization_type == QuantizationType::Asymmetric;
    const bool is_signed = m_attrs.quantization_dt == element::i8;
    const float q_min = asym ? (is_signed ? -128.f : 0.f) : (is_signed ? -127.f : 0.f);
    const float q_max = is_signed ? 127.f : 255.f;

    const size_t rank = in_shape.size();
    std::vector<size_t> group(rank);
    for (size_t d = 0; d < rank; ++d) {
        group[d] = static_cast<size_t>(std::min<uint64_t>(m_attrs.group_sizes[d], in_shape[d]));
        group[d] = std::max<size_t>(group[d], 1);
    }
    const auto& scale_shape = outputs[1].get_shape();
    const size_t n_groups = shape_size(scale_shape);
    const size_t n_elems = shape_size(in_shape);

    // Flat index of the group of every input element.
    std::vector<size_t> group_of(n_elems);
    {
        std::vector<size_t> coord(rank, 0);
        for (size_t i = 0; i < n_elems; ++i) {
            size_t g = 0;
            for (size_t d = 0; d < rank; ++d) {
                g = g * scale_shape[d] + coord[d] / group[d];
            }
            group_of[i] = g;
            for (size_t d = rank; d-- > 0;) {
                if (++coord[d] < in_shape[d]) {
                    break;
                }
                coord[d] = 0;
            }
        }
    }

    std::vector<float> lo(n_groups, 0.f), hi(n_groups, 0.f);
    for (size_t i = 0; i < n_elems; ++i) {
        const float x = read_float(input, i);
        const size_t g = group_of[i];
        if (asym) {
            lo[g] = std::min(lo[g], x);
            hi[g] = std::max(hi[g], x);
        } else {
            hi[g] = std::max(hi[g], std::abs(x));
        }
    }

    std::vector<float> scale(n_groups), zp(n_groups, 0.f);
    for (size_t g = 0; g < n_groups; ++g) {
        const float range = asym ? (hi[g] - lo[g]) / (q_max - q_min) : hi[g] / q_max;
        scale[g] = range > 0.f ? range : 1.f;
        if (asym) {
            zp[g] = std::min(std::max(std::nearbyint(q_min - lo[g] / scale[g]), q_min), q_max);
        }
        write_value(outputs[1], g, scale[g]);
        if (asym) {
            write_value(outputs[2], g, zp[g]);
        }
    }

    for (size_t i = 0; i < n_elems; ++i) {
        const size_t g = group_of[i];
        const float q = std::nearbyint(read_float(input, i) / scale[g]) + zp[g];
        write_value(outputs[0], i, std::min(std::max(q, q_min), q_max));
    }
    return true;
}

}  // namespace internal
}  // namespace op

std::ostream& operator<<(std::ostream& s,
                         const ov::op::internal::DynamicQuantize::QuantizationType& quantization_type) {
    return s << ov::as_string(quantization_type);
}

std::ostream& operator<<(std::ostream& s,
                         const ov::op::internal::DynamicQuantize::OutputStorageType& output_storage_type) {
    return s << ov::as_string(output_storage_type);
}

template <>
OPENVINO_API EnumNames<ov::op::internal::DynamicQuantize::QuantizationType>&
EnumNames<ov::op::internal::DynamicQuantize::QuantizationType>::get() {
    static auto enum_names = EnumNames<ov::op::internal::DynamicQuantize::QuantizationType>(
        "ov::op::internal::DynamicQuantize::QuantizationType",
        {
            {"symmetric", ov::op::internal::DynamicQuantize::QuantizationType::Symmetric},
            {"asymmetric", ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric},
        });
    return enum_names;
}

template <>
OPENVINO_API EnumNames<ov::op::internal::DynamicQuantize::OutputStorageType>&
EnumNames<ov::op::internal::DynamicQuantize::OutputStorageType>::get() {
    static auto enum_names = EnumNames<ov::op::internal::DynamicQuantize::OutputStorageType>(
        "ov::op::internal::DynamicQuantize::OutputStorageType",
        {
            {"planar", ov::op::internal::DynamicQuantize::OutputStorageType::Planar},
            {"interleaved_scales_zp", ov::op::internal::DynamicQuantize::OutputStorageType::InterleavedScalesZP},
        });
    return enum_names;
}

}  // namespace ov
