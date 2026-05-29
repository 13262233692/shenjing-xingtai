#pragma once

#include <napi.h>
#include <vector>
#include <string>
#include <memory>
#include <map>
#include <fstream>
#include <iostream>
#include <atomic>
#include <mutex>

struct Tensor {
    std::vector<int64_t> dims;
    std::vector<float> data;
    std::string name;
};

struct LayerInfo {
    std::string name;
    std::string type;
    std::vector<int64_t> inputShape;
    std::vector<int64_t> outputShape;
    std::map<std::string, std::string> attributes;
};

#pragma pack(push, 1)
struct SpikeEventPacked {
    uint64_t timestamp;
    uint32_t neuronId;
    float value;
};
#pragma pack(pop)

static_assert(sizeof(SpikeEventPacked) == 16, "SpikeEventPacked must be exactly 16 bytes");

struct SpikeEvent {
    uint64_t timestamp;
    uint32_t neuronId;
    float value;
    
    SpikeEvent(uint64_t t, uint32_t id, float v) : timestamp(t), neuronId(id), value(v) {}
};

class SpikeBuffer {
public:
    SpikeBuffer() : refCount_(0), data_(nullptr), size_(0), capacity_(0) {}
    
    ~SpikeBuffer() {
        if (data_) {
            free(data_);
            data_ = nullptr;
        }
    }
    
    SpikeEventPacked* data() { return data_; }
    const SpikeEventPacked* data() const { return data_; }
    size_t size() const { return size_; }
    size_t capacity() const { return capacity_; }
    size_t bytes() const { return size_ * sizeof(SpikeEventPacked); }
    
    void reserve(size_t count) {
        if (count > capacity_) {
            SpikeEventPacked* newData = static_cast<SpikeEventPacked*>(
                realloc(data_, count * sizeof(SpikeEventPacked))
            );
            if (newData) {
                data_ = newData;
                capacity_ = count;
            }
        }
    }
    
    void push_back(uint64_t t, uint32_t id, float v) {
        if (size_ >= capacity_) {
            reserve(capacity_ == 0 ? 1024 : capacity_ * 2);
        }
        data_[size_].timestamp = t;
        data_[size_].neuronId = id;
        data_[size_].value = v;
        size_++;
    }
    
    void clear() {
        size_ = 0;
    }
    
    void shrink_to_fit() {
        if (size_ < capacity_) {
            SpikeEventPacked* newData = static_cast<SpikeEventPacked*>(
                realloc(data_, size_ * sizeof(SpikeEventPacked))
            );
            if (newData) {
                data_ = newData;
                capacity_ = size_;
            }
        }
    }
    
    void ref() { refCount_.fetch_add(1, std::memory_order_acq_rel); }
    void unref() { 
        if (refCount_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            delete this;
        }
    }
    
    static void FinalizeCallback(Napi::Env env, SpikeBuffer* buffer) {
        buffer->unref();
    }

private:
    std::atomic<int> refCount_;
    SpikeEventPacked* data_;
    size_t size_;
    size_t capacity_;
};

struct ModelInfo {
    std::string name;
    std::vector<int64_t> inputShape;
    std::vector<int64_t> outputShape;
    int layerCount;
    int64_t paramCount;
    std::vector<LayerInfo> layers;
};

struct ConversionConfig {
    std::string neuronType;
    float threshold;
    float leakFactor;
    int timeSteps;
    std::string encodingMethod;
    std::string outputFormat;
    bool returnEventsToJS;
    size_t chunkSize;
};

struct ConversionResult {
    std::string outputFile;
    int64_t eventCount;
    int layerCount;
    std::string summary;
    SpikeBuffer* events;
    int chunkCount;
};

struct ChunkInfo {
    size_t startIndex;
    size_t count;
    SpikeBuffer* buffer;
};
