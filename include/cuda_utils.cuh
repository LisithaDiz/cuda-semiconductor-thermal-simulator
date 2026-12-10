#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace thermal {

/**
 * @brief Throw a descriptive std::runtime_error when a CUDA runtime call fails.
 */
inline void check_cuda_error(cudaError_t err,
                             const char* expr,
                             const char* file,
                             int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "CUDA error at " << file << ":" << line
            << " for `" << expr << "`: "
            << cudaGetErrorString(err)
            << " (" << cudaGetErrorName(err) << ")";
        throw std::runtime_error(oss.str());
    }
}

#define CUDA_CHECK(call) ::thermal::check_cuda_error((call), #call, __FILE__, __LINE__)

#define CUDA_CHECK_LAST_ERROR() \
    ::thermal::check_cuda_error(cudaGetLastError(), "cudaGetLastError()", __FILE__, __LINE__)

/**
 * @brief RAII wrapper for typed device memory allocated via cudaMalloc/cudaFree.
 */
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count_ > 0) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes()));
        }
    }

    ~DeviceBuffer() {
        reset();
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    void copy_from_host(const T* host_src, std::size_t count) {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::copy_from_host count exceeds buffer size");
        }
        if (count > 0) {
            CUDA_CHECK(cudaMemcpy(ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void copy_to_host(T* host_dst, std::size_t count) const {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::copy_to_host count exceeds buffer size");
        }
        if (count > 0) {
            CUDA_CHECK(cudaMemcpy(host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }

    void swap(DeviceBuffer& other) noexcept {
        std::swap(ptr_, other.ptr_);
        std::swap(count_, other.count_);
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return count_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

/**
 * @brief RAII wrapper for CUDA timing events.
 */
class CudaEvent {
public:
    CudaEvent() {
        CUDA_CHECK(cudaEventCreate(&event_));
    }

    ~CudaEvent() {
        if (event_ != nullptr) {
            cudaEventDestroy(event_);
            event_ = nullptr;
        }
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    void record(cudaStream_t stream = 0) const {
        CUDA_CHECK(cudaEventRecord(event_, stream));
    }

    void synchronize() const {
        CUDA_CHECK(cudaEventSynchronize(event_));
    }

    float elapsed_ms_since(const CudaEvent& start) const {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, event_));
        return ms;
    }

    cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

} // namespace thermal
