#include <napi.h>
#include "common.h"
#include "onnx_parser.h"
#include "aer_generator.h"
#include <unordered_map>
#include <mutex>
#include <cstring>

static std::mutex g_generatorMutex;
static std::unordered_map<uint64_t, std::unique_ptr<AerGenerator>> g_generators;
static uint64_t g_nextGeneratorId = 0;

static std::mutex g_bufferMutex;
static std::unordered_map<uint64_t, SpikeBuffer*> g_buffers;
static uint64_t g_nextBufferId = 0;

uint64_t registerBuffer(SpikeBuffer* buffer) {
    std::lock_guard<std::mutex> lock(g_bufferMutex);
    uint64_t id = g_nextBufferId++;
    g_buffers[id] = buffer;
    return id;
}

SpikeBuffer* getBuffer(uint64_t id) {
    std::lock_guard<std::mutex> lock(g_bufferMutex);
    auto it = g_buffers.find(id);
    if (it != g_buffers.end()) {
        return it->second;
    }
    return nullptr;
}

void unregisterBuffer(uint64_t id) {
    std::lock_guard<std::mutex> lock(g_bufferMutex);
    g_buffers.erase(id);
}

Napi::Value GetModelInfo(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 1 || !info[0].IsString()) {
        Napi::TypeError::New(env, "String expected as file path").ThrowAsJavaScriptException();
        return env.Null();
    }
    
    std::string filePath = info[0].As<Napi::String>().Utf8Value();
    
    OnnxParser parser;
    if (!parser.parse(filePath)) {
        Napi::Error::New(env, "Failed to parse ONNX file").ThrowAsJavaScriptException();
        return env.Null();
    }
    
    ModelInfo modelInfo = parser.getModelInfo();
    
    Napi::Object result = Napi::Object::New(env);
    result.Set("name", Napi::String::New(env, modelInfo.name));
    result.Set("layerCount", Napi::Number::New(env, modelInfo.layerCount));
    result.Set("paramCount", Napi::Number::New(env, (double)modelInfo.paramCount));
    
    Napi::Array inputShape = Napi::Array::New(env, modelInfo.inputShape.size());
    for (size_t i = 0; i < modelInfo.inputShape.size(); ++i) {
        inputShape.Set(i, Napi::Number::New(env, (double)modelInfo.inputShape[i]));
    }
    result.Set("inputShape", inputShape);
    
    Napi::Array outputShape = Napi::Array::New(env, modelInfo.outputShape.size());
    for (size_t i = 0; i < modelInfo.outputShape.size(); ++i) {
        outputShape.Set(i, Napi::Number::New(env, (double)modelInfo.outputShape[i]));
    }
    result.Set("outputShape", outputShape);
    
    Napi::Array layers = Napi::Array::New(env, modelInfo.layers.size());
    for (size_t i = 0; i < modelInfo.layers.size(); ++i) {
        const auto& layer = modelInfo.layers[i];
        Napi::Object layerObj = Napi::Object::New(env);
        layerObj.Set("name", Napi::String::New(env, layer.name));
        layerObj.Set("type", Napi::String::New(env, layer.type));
        layers.Set(i, layerObj);
    }
    result.Set("layers", layers);
    
    return result;
}

Napi::Value ConvertOnnxToAer(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 3) {
        Napi::TypeError::New(env, "Expected inputPath, outputPath, and config").ThrowAsJavaScriptException();
        return env.Null();
    }
    
    if (!info[0].IsString() || !info[1].IsString() || !info[2].IsObject()) {
        Napi::TypeError::New(env, "Invalid argument types").ThrowAsJavaScriptException();
        return env.Null();
    }
    
    std::string inputPath = info[0].As<Napi::String>().Utf8Value();
    std::string outputPath = info[1].As<Napi::String>().Utf8Value();
    Napi::Object configObj = info[2].As<Napi::Object>();
    
    ConversionConfig config;
    config.neuronType = configObj.Get("neuronType").As<Napi::String>().Utf8Value();
    config.threshold = configObj.Get("threshold").As<Napi::Number>().FloatValue();
    config.leakFactor = configObj.Get("leakFactor").As<Napi::Number>().FloatValue();
    config.timeSteps = configObj.Get("timeSteps").As<Napi::Number>().Int32Value();
    config.encodingMethod = configObj.Get("encodingMethod").As<Napi::String>().Utf8Value();
    config.outputFormat = configObj.Get("outputFormat").As<Napi::String>().Utf8Value();
    
    config.returnEventsToJS = configObj.Has("returnEventsToJS") && 
                              configObj.Get("returnEventsToJS").As<Napi::Boolean>().Value();
    config.chunkSize = configObj.Has("chunkSize") ? 
                        static_cast<size_t>(configObj.Get("chunkSize").As<Napi::Number>().Int64Value()) : 100000;
    
    OnnxParser parser;
    if (!parser.parse(inputPath)) {
        Napi::Error::New(env, "Failed to parse ONNX file").ThrowAsJavaScriptException();
        return env.Null();
    }
    
    std::unique_ptr<AerGenerator> generator = std::make_unique<AerGenerator>(config);
    ConversionResult result;
    
    try {
        result = generator->convert(parser, outputPath);
    } catch (const std::exception& e) {
        Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
        return env.Null();
    }
    
    Napi::Object resultObj = Napi::Object::New(env);
    resultObj.Set("outputFile", Napi::String::New(env, result.outputFile));
    resultObj.Set("eventCount", Napi::Number::New(env, (double)result.eventCount));
    resultObj.Set("layerCount", Napi::Number::New(env, result.layerCount));
    resultObj.Set("summary", Napi::String::New(env, result.summary));
    
    if (config.returnEventsToJS && result.events != nullptr) {
        uint64_t bufferId = registerBuffer(result.events);
        resultObj.Set("bufferId", Napi::Number::New(env, (double)bufferId));
        resultObj.Set("chunkCount", Napi::Number::New(env, result.chunkCount));
        resultObj.Set("chunkSize", Napi::Number::New(env, (double)config.chunkSize));
        
        std::lock_guard<std::mutex> lock(g_generatorMutex);
        g_generators[bufferId] = std::move(generator);
    }
    
    return resultObj;
}

Napi::Value GetEventsChunk(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsNumber()) {
        Napi::TypeError::New(env, "Expected bufferId (number) and chunkIndex (number)").ThrowAsJavaScriptException();
        return env.Null();
    }
    
    uint64_t bufferId = static_cast<uint64_t>(info[0].As<Napi::Number>().Int64Value());
    int chunkIndex = info[1].As<Napi::Number>().Int32Value();
    
    size_t chunkSize = 100000;
    if (info.Length() >= 3 && info[2].IsNumber()) {
        chunkSize = static_cast<size_t>(info[2].As<Napi::Number>().Int64Value());
    }
    
    SpikeBuffer* buffer = getBuffer(bufferId);
    if (!buffer) {
        Napi::Error::New(env, "Invalid bufferId or buffer already released").ThrowAsJavaScriptException();
        return env.Null();
    }
    
    size_t start = static_cast<size_t>(chunkIndex) * chunkSize;
    if (start >= buffer->size()) {
        Napi::Error::New(env, "Chunk index out of range").ThrowAsJavaScriptException();
        return env.Null();
    }
    
    size_t count = std::min(chunkSize, buffer->size() - start);
    
    buffer->ref();
    
    Napi::ArrayBuffer arrayBuffer = Napi::ArrayBuffer::NewExternal(
        env,
        buffer->data() + start,
        count * sizeof(SpikeEventPacked),
        &SpikeBuffer::FinalizeCallback,
        buffer
    );
    
    Napi::Uint8Array byteArray = Napi::Uint8Array::New(env, count * sizeof(SpikeEventPacked), arrayBuffer, 0);
    
    Napi::Object result = Napi::Object::New(env);
    result.Set("data", byteArray);
    result.Set("count", Napi::Number::New(env, (double)count));
    result.Set("startIndex", Napi::Number::New(env, (double)start));
    result.Set("eventSize", Napi::Number::New(env, sizeof(SpikeEventPacked)));
    
    Napi::Object layout = Napi::Object::New(env);
    layout.Set("timestampOffset", Napi::Number::New(env, offsetof(SpikeEventPacked, timestamp)));
    layout.Set("timestampSize", Napi::Number::New(env, sizeof(uint64_t)));
    layout.Set("neuronIdOffset", Napi::Number::New(env, offsetof(SpikeEventPacked, neuronId)));
    layout.Set("neuronIdSize", Napi::Number::New(env, sizeof(uint32_t)));
    layout.Set("valueOffset", Napi::Number::New(env, offsetof(SpikeEventPacked, value)));
    layout.Set("valueSize", Napi::Number::New(env, sizeof(float)));
    result.Set("layout", layout);
    
    return result;
}

Napi::Value ReleaseEventsBuffer(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 1 || !info[0].IsNumber()) {
        Napi::TypeError::New(env, "Expected bufferId (number)").ThrowAsJavaScriptException();
        return env.Null();
    }
    
    uint64_t bufferId = static_cast<uint64_t>(info[0].As<Napi::Number>().Int64Value());
    
    {
        std::lock_guard<std::mutex> lock(g_bufferMutex);
        auto it = g_buffers.find(bufferId);
        if (it != g_buffers.end()) {
            it->second->unref();
            g_buffers.erase(it);
        }
    }
    
    {
        std::lock_guard<std::mutex> lock(g_generatorMutex);
        auto it = g_generators.find(bufferId);
        if (it != g_generators.end()) {
            it->second->releaseEvents();
            g_generators.erase(it);
        }
    }
    
    return Napi::Boolean::New(env, true);
}

Napi::Value GetMemoryUsage(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    size_t totalBufferBytes = 0;
    size_t bufferCount = 0;
    
    {
        std::lock_guard<std::mutex> lock(g_bufferMutex);
        bufferCount = g_buffers.size();
        for (const auto& pair : g_buffers) {
            totalBufferBytes += pair.second->bytes();
        }
    }
    
    Napi::Object result = Napi::Object::New(env);
    result.Set("activeBuffers", Napi::Number::New(env, (double)bufferCount));
    result.Set("totalBytes", Napi::Number::New(env, (double)totalBufferBytes));
    result.Set("totalMB", Napi::Number::New(env, (double)totalBufferBytes / (1024 * 1024)));
    
    return result;
}

Napi::Value GetEventsAsTypedArray(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 1 || !info[0].IsNumber()) {
        Napi::TypeError::New(env, "Expected bufferId (number)").ThrowAsJavaScriptException();
        return env.Null();
    }
    
    uint64_t bufferId = static_cast<uint64_t>(info[0].As<Napi::Number>().Int64Value());
    
    SpikeBuffer* buffer = getBuffer(bufferId);
    if (!buffer) {
        Napi::Error::New(env, "Invalid bufferId or buffer already released").ThrowAsJavaScriptException();
        return env.Null();
    }
    
    buffer->ref();
    
    Napi::ArrayBuffer arrayBuffer = Napi::ArrayBuffer::NewExternal(
        env,
        buffer->data(),
        buffer->bytes(),
        &SpikeBuffer::FinalizeCallback,
        buffer
    );
    
    Napi::Uint8Array byteArray = Napi::Uint8Array::New(env, buffer->bytes(), arrayBuffer, 0);
    
    Napi::Object result = Napi::Object::New(env);
    result.Set("data", byteArray);
    result.Set("count", Napi::Number::New(env, (double)buffer->size()));
    result.Set("eventSize", Napi::Number::New(env, sizeof(SpikeEventPacked)));
    
    Napi::Object layout = Napi::Object::New(env);
    layout.Set("timestampOffset", Napi::Number::New(env, offsetof(SpikeEventPacked, timestamp)));
    layout.Set("timestampSize", Napi::Number::New(env, sizeof(uint64_t)));
    layout.Set("neuronIdOffset", Napi::Number::New(env, offsetof(SpikeEventPacked, neuronId)));
    layout.Set("neuronIdSize", Napi::Number::New(env, sizeof(uint32_t)));
    layout.Set("valueOffset", Napi::Number::New(env, offsetof(SpikeEventPacked, value)));
    layout.Set("valueSize", Napi::Number::New(env, sizeof(float)));
    result.Set("layout", layout);
    
    return result;
}

Napi::Object Init(Napi::Env env, Napi::Object exports) {
    exports.Set(Napi::String::New(env, "getModelInfo"),
                Napi::Function::New(env, GetModelInfo));
    exports.Set(Napi::String::New(env, "convertOnnxToAer"),
                Napi::Function::New(env, ConvertOnnxToAer));
    exports.Set(Napi::String::New(env, "getEventsChunk"),
                Napi::Function::New(env, GetEventsChunk));
    exports.Set(Napi::String::New(env, "getEventsAsTypedArray"),
                Napi::Function::New(env, GetEventsAsTypedArray));
    exports.Set(Napi::String::New(env, "releaseEventsBuffer"),
                Napi::Function::New(env, ReleaseEventsBuffer));
    exports.Set(Napi::String::New(env, "getMemoryUsage"),
                Napi::Function::New(env, GetMemoryUsage));
    
    Napi::Object constants = Napi::Object::New(env);
    constants.Set("EVENT_SIZE", Napi::Number::New(env, sizeof(SpikeEventPacked)));
    constants.Set("TIMESTAMP_OFFSET", Napi::Number::New(env, offsetof(SpikeEventPacked, timestamp)));
    constants.Set("NEURON_ID_OFFSET", Napi::Number::New(env, offsetof(SpikeEventPacked, neuronId)));
    constants.Set("VALUE_OFFSET", Napi::Number::New(env, offsetof(SpikeEventPacked, value)));
    exports.Set("constants", constants);
    
    return exports;
}

NODE_API_MODULE(neuromorphic_compiler, Init)
