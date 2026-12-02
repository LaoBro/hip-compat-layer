// rocm-compat: MIOpen 算子包装的占位实现（PyTorch 专用）
//
// 为什么需要：Windows HIP SDK 不带 MIOpen，我们把 aten 里 miopen 的 .cpp 从构建里排除了
// （USE_MIOPEN=OFF），但 ATen 的算子注册表仍然引用 at::native::miopen_* 这 9 个包装函数，
// 于是 torch_hip.dll 链接时它们是未定义符号。
//
// 这些算子只能被显式调用（torch.cuda 上的 miopen_* 或 cuDNN 后端被选到 MIOpen 时），
// 默认的卷积/BN/RNN 走 im2col+hipBLAS 回退，不会碰这里。所以这里只做“被调用就抛”的占位。

#include <ATen/core/Tensor.h>

#include <c10/core/Scalar.h>

#include <optional>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace at {
namespace native {
  ::std::tuple<at::Tensor,at::Tensor,at::Tensor> miopen_batch_norm(const at::Tensor & input, const at::Tensor & weight, const ::std::optional<at::Tensor> & bias, const ::std::optional<at::Tensor> & running_mean, const ::std::optional<at::Tensor> & running_var, bool training, double exponential_average_factor, double epsilon) {
    throw std::runtime_error("MIOpen is not available in this ROCm build (Windows HIP SDK 5.7); at::native::miopen_batch_norm cannot be executed.");
  }
  ::std::tuple<at::Tensor,at::Tensor,at::Tensor> miopen_batch_norm_backward(const at::Tensor & input, const at::Tensor & grad_output, const at::Tensor & weight, const ::std::optional<at::Tensor> & running_mean, const ::std::optional<at::Tensor> & running_var, const ::std::optional<at::Tensor> & save_mean, const ::std::optional<at::Tensor> & save_var, double epsilon) {
    throw std::runtime_error("MIOpen is not available in this ROCm build (Windows HIP SDK 5.7); at::native::miopen_batch_norm_backward cannot be executed.");
  }
  at::Tensor miopen_convolution(const at::Tensor & self, const at::Tensor & weight, const ::std::optional<at::Tensor> & bias, at::IntArrayRef padding, at::IntArrayRef stride, at::IntArrayRef dilation, int64_t groups, bool benchmark, bool deterministic) {
    throw std::runtime_error("MIOpen is not available in this ROCm build (Windows HIP SDK 5.7); at::native::miopen_convolution cannot be executed.");
  }
  at::Tensor miopen_convolution_transpose(const at::Tensor & self, const at::Tensor & weight, const ::std::optional<at::Tensor> & bias, at::IntArrayRef padding, at::IntArrayRef output_padding, at::IntArrayRef stride, at::IntArrayRef dilation, int64_t groups, bool benchmark, bool deterministic) {
    throw std::runtime_error("MIOpen is not available in this ROCm build (Windows HIP SDK 5.7); at::native::miopen_convolution_transpose cannot be executed.");
  }
  at::Tensor miopen_depthwise_convolution(const at::Tensor & self, const at::Tensor & weight, const ::std::optional<at::Tensor> & bias, at::IntArrayRef padding, at::IntArrayRef stride, at::IntArrayRef dilation, int64_t groups, bool benchmark, bool deterministic) {
    throw std::runtime_error("MIOpen is not available in this ROCm build (Windows HIP SDK 5.7); at::native::miopen_depthwise_convolution cannot be executed.");
  }
  at::Tensor miopen_convolution_relu(const at::Tensor & self, const at::Tensor & weight, const ::std::optional<at::Tensor> & bias, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups) {
    throw std::runtime_error("MIOpen is not available in this ROCm build (Windows HIP SDK 5.7); at::native::miopen_convolution_relu cannot be executed.");
  }
  at::Tensor miopen_convolution_add_relu(const at::Tensor & self, const at::Tensor & weight, const at::Tensor & z, const ::std::optional<at::Scalar> & alpha, const ::std::optional<at::Tensor> & bias, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups) {
    throw std::runtime_error("MIOpen is not available in this ROCm build (Windows HIP SDK 5.7); at::native::miopen_convolution_add_relu cannot be executed.");
  }
  ::std::tuple<at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor> miopen_rnn(const at::Tensor & input, at::TensorList weight, int64_t weight_stride0, const at::Tensor & hx, const ::std::optional<at::Tensor> & cx, int64_t mode, int64_t hidden_size, int64_t num_layers, bool batch_first, double dropout, bool train, bool bidirectional, at::IntArrayRef batch_sizes, const ::std::optional<at::Tensor> & dropout_state) {
    throw std::runtime_error("MIOpen is not available in this ROCm build (Windows HIP SDK 5.7); at::native::miopen_rnn cannot be executed.");
  }
  ::std::tuple<at::Tensor,at::Tensor,at::Tensor,::std::vector<at::Tensor>> miopen_rnn_backward(const at::Tensor & input, at::TensorList weight, int64_t weight_stride0, const at::Tensor & weight_buf, const at::Tensor & hx, const ::std::optional<at::Tensor> & cx, const at::Tensor & output, const ::std::optional<at::Tensor> & grad_output, const ::std::optional<at::Tensor> & grad_hy, const ::std::optional<at::Tensor> & grad_cy, int64_t mode, int64_t hidden_size, int64_t num_layers, bool batch_first, double dropout, bool train, bool bidirectional, at::IntArrayRef batch_sizes, const ::std::optional<at::Tensor> & dropout_state, const at::Tensor & reserve, ::std::array<bool,4> output_mask) {
    throw std::runtime_error("MIOpen is not available in this ROCm build (Windows HIP SDK 5.7); at::native::miopen_rnn_backward cannot be executed.");
  }
} // namespace native
} // namespace at