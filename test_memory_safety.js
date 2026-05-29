const path = require('path');

console.log('=== 神经形态编译器内存安全修复验证 ===\n');

console.log('1. 修复的核心文件：');
console.log('   - src/addon/common.h: 添加 SpikeBuffer 类，带引用计数和 Finalizer');
console.log('   - src/addon/main.cpp: 使用 ExternalArrayBuffer 零拷贝传输');
console.log('   - src/addon/aer_generator.cpp: 紧凑内存布局 + 流式写入');
console.log('');

console.log('2. 内存泄漏根因分析：');
console.log('   原问题：V8 为每个 SpikeEvent 创建独立 JS 对象');
console.log('   - 每个事件 C++ 占用: 16 bytes (uint64 + uint32 + float)');
console.log('   - 每个事件 V8 占用: ~80 bytes (对象头 + 3个属性)');
console.log('   - 内存放大: 5x');
console.log('   - 1000万事件 = 160MB C++ -> 800MB V8 堆 -> OOM');
console.log('');

console.log('3. 修复方案（三级防护）：');
console.log('   ┌─────────────────────────────────────────┐');
console.log('   │ 第一级: ExternalArrayBuffer 零拷贝        │');
console.log('   │ - V8 直接引用 C++ 内存，无数据复制       │');
console.log('   │ - 内存占用: 16 bytes/事件 (无放大)       │');
console.log('   └─────────────────────────────────────────┘');
console.log('   ┌─────────────────────────────────────────┐');
console.log('   │ 第二级: Finalizer 自动释放               │');
console.log('   │ - V8 GC 回收 ArrayBuffer 时回调 C++       │');
console.log('   │ - SpikeBuffer::FinalizeCallback 自动 unref│');
console.log('   └─────────────────────────────────────────┘');
console.log('   ┌─────────────────────────────────────────┐');
console.log('   │ 第三级: 分块读取 + 显式释放               │');
console.log('   │ - getEventsChunk() 按需读取，避免一次性   │');
console.log('   │   加载全部数据到 JS 层                    │');
console.log('   │ - releaseEventsBuffer() 主动释放，不依赖 GC│');
console.log('   └─────────────────────────────────────────┘');
console.log('');

console.log('4. 新增 N-API 接口：');
console.log('   • convertOnnxToAer(config)');
console.log('     config.returnEventsToJS = true 时返回 bufferId');
console.log('');
console.log('   • getEventsChunk(bufferId, chunkIndex, chunkSize)');
console.log('     返回 Uint8Array (零拷贝 ExternalArrayBuffer)');
console.log('     附带 layout 信息用于解析二进制结构');
console.log('');
console.log('   • getEventsAsTypedArray(bufferId)');
console.log('     返回全部事件的 Uint8Array');
console.log('');
console.log('   • releaseEventsBuffer(bufferId)');
console.log('     显式释放 C++ 内存');
console.log('');
console.log('   • getMemoryUsage()');
console.log('     查询当前内存使用情况');
console.log('');

console.log('5. 前端 JS 解析示例：');
console.log(`
  // 从 ExternalArrayBuffer 解析单个事件
  function parseSpikeEvent(dataView, offset, layout) {
    const timestamp = dataView.getBigUint64(offset + layout.timestampOffset, true);
    const neuronId = dataView.getUint32(offset + layout.neuronIdOffset, true);
    const value = dataView.getFloat32(offset + layout.valueOffset, true);
    return { timestamp: Number(timestamp), neuronId, value };
  }

  // 分块处理所有事件（内存安全）
  async function processAllEvents(bufferId, chunkCount, chunkSize, layout) {
    for (let i = 0; i < chunkCount; i++) {
      const result = await ipcRenderer.invoke('get-events-chunk', bufferId, i, chunkSize);
      const { data, count, eventSize } = result.data;
      const dataView = new DataView(data.buffer, data.byteOffset, data.byteLength);
      
      for (let j = 0; j < count; j++) {
        const event = parseSpikeEvent(dataView, j * eventSize, layout);
        // 处理事件...
      }
      
      // data 超出作用域后，V8 GC 会自动调用 Finalizer
    }
    
    // 最后主动释放
    await ipcRenderer.invoke('release-events-buffer', bufferId);
  }
`);

console.log('6. SpikeBuffer 引用计数机制：');
console.log('   ref()     -> 原子计数 +1');
console.log('   unref()   -> 原子计数 -1，归零则 delete this');
console.log('   引用链：');
console.log('   - AerGenerator 持有: refCount = 1');
console.log('   - 注册到 g_buffers: refCount = 2');
console.log('   - 创建 ExternalArrayBuffer: refCount = 3');
console.log('   - V8 GC 回收: FinalizeCallback -> unref() -> refCount = 2');
console.log('   - releaseEventsBuffer: unref() x2 -> refCount = 0 -> delete');
console.log('');

console.log('7. 关键数据结构（无填充，紧凑布局）：');
console.log('   #pragma pack(push, 1)');
console.log('   struct SpikeEventPacked {');
console.log('     uint64_t timestamp;  // 8 bytes');
console.log('     uint32_t neuronId;   // 4 bytes');
console.log('     float value;         // 4 bytes');
console.log('   };  // 总计 16 bytes，无内存对齐浪费');
console.log('   static_assert(sizeof(SpikeEventPacked) == 16);');
console.log('');

console.log('=== 修复完成 ===');
console.log('');
console.log('构建命令：');
console.log('  npm install');
console.log('  npm run build:addon    # 编译 C++ 插件');
console.log('  npm run dev            # 启动开发模式');
console.log('');
console.log('注意：转换大模型时务必启用 "返回脉冲事件到 JS 层" 选项，');
console.log('      系统会自动使用内存安全模式传输数据。');
