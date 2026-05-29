import React, { useState, useEffect } from 'react';
const { ipcRenderer } = window.require('electron');
import RasterPlot from './components/RasterPlot';

function App() {
  const [inputPath, setInputPath] = useState('');
  const [outputPath, setOutputPath] = useState('');
  const [modelInfo, setModelInfo] = useState(null);
  const [logs, setLogs] = useState([]);
  const [isConverting, setIsConverting] = useState(false);
  const [progress, setProgress] = useState(0);
  const [activeBufferId, setActiveBufferId] = useState(null);
  const [memoryUsage, setMemoryUsage] = useState(null);
  const [returnEventsToJS, setReturnEventsToJS] = useState(false);
  const [rasterData, setRasterData] = useState(null);
  const [rasterStats, setRasterStats] = useState(null);
  
  const [config, setConfig] = useState({
    neuronType: 'LIF',
    threshold: 1.0,
    leakFactor: 0.9,
    timeSteps: 100,
    encodingMethod: 'rate',
    outputFormat: 'aer',
    returnEventsToJS: false,
    chunkSize: 100000
  });

  const addLog = (message, type = 'info') => {
    setLogs(prev => [...prev, { message, type, time: new Date().toLocaleTimeString() }]);
  };

  useEffect(() => {
    const interval = setInterval(async () => {
      const result = await ipcRenderer.invoke('get-memory-usage');
      if (result.success) {
        setMemoryUsage(result.data);
      }
    }, 2000);
    return () => clearInterval(interval);
  }, []);

  const parseSpikeEvent = (dataView, offset, layout) => {
    const timestamp = dataView.getBigUint64(offset + layout.timestampOffset, true);
    const neuronId = dataView.getUint32(offset + layout.neuronIdOffset, true);
    const value = dataView.getFloat32(offset + layout.valueOffset, true);
    return { timestamp: Number(timestamp), neuronId, value };
  };

  const processEventsChunk = async (bufferId, chunkIndex, chunkSize, layout) => {
    const result = await ipcRenderer.invoke('get-events-chunk', bufferId, chunkIndex, chunkSize);
    if (result.success) {
      const { data, count, eventSize } = result.data;
      const events = [];
      const dataView = new DataView(data.buffer, data.byteOffset, data.byteLength);
      
      for (let i = 0; i < count; i++) {
        const event = parseSpikeEvent(dataView, i * eventSize, layout);
        events.push(event);
      }
      
      return events;
    }
    return [];
  };

  const handleReleaseBuffer = async () => {
    if (activeBufferId !== null) {
      const result = await ipcRenderer.invoke('release-events-buffer', activeBufferId);
      if (result.success) {
        addLog(`已释放缓冲区 ID: ${activeBufferId}`, 'info');
        setActiveBufferId(null);
        setRasterData(null);
        setRasterStats(null);
      } else {
        addLog(`释放缓冲区失败: ${result.error}`, 'error');
      }
    }
  };

  const handleSelectOnnxFile = async () => {
    const path = await ipcRenderer.invoke('select-onnx-file');
    if (path) {
      setInputPath(path);
      addLog(`已选择模型文件: ${path}`, 'info');
      
      const result = await ipcRenderer.invoke('get-model-info', path);
      if (result.success) {
        setModelInfo(result.data);
        addLog('模型信息加载成功', 'success');
      } else {
        addLog(`加载模型信息失败: ${result.error}`, 'error');
      }
    }
  };

  const handleSelectOutputDirectory = async () => {
    const path = await ipcRenderer.invoke('select-output-directory');
    if (path) {
      setOutputPath(path);
      addLog(`已选择输出目录: ${path}`, 'info');
    }
  };

  const handleConvert = async () => {
    if (!inputPath || !outputPath) {
      addLog('请先选择输入文件和输出目录', 'error');
      return;
    }

    if (activeBufferId !== null) {
      addLog('正在释放之前的缓冲区...', 'info');
      await ipcRenderer.invoke('release-events-buffer', activeBufferId);
      setActiveBufferId(null);
    }

    const fullConfig = { ...config, returnEventsToJS };

    setIsConverting(true);
    setProgress(0);
    addLog('开始转换模型...', 'info');
    addLog(`内存安全模式: ${returnEventsToJS ? '启用（事件数据将通过ExternalArrayBuffer零拷贝传输）' : '禁用（仅写入文件）'}`, 'info');

    try {
      const result = await ipcRenderer.invoke('convert-model', {
        inputPath,
        outputPath,
        config: fullConfig
      });

      if (result.success) {
        setProgress(100);
        addLog('转换完成!', 'success');
        addLog(`输出文件: ${result.data.outputFile}`, 'success');
        addLog(`脉冲事件总数: ${result.data.eventCount}`, 'info');
        addLog(`网络层数: ${result.data.layerCount}`, 'info');
        
        if (result.data.bufferId !== undefined) {
          setActiveBufferId(result.data.bufferId);
          const memMB = (result.data.eventCount * 16) / (1024 * 1024);
          addLog(`脉冲数据缓冲区 ID: ${result.data.bufferId}`, 'info');
          addLog(`数据大小: ${memMB.toFixed(2)} MB (${result.data.eventCount * 16} 字节)`, 'info');
          addLog(`分块数量: ${result.data.chunkCount}`, 'info');
          
          setRasterData({
            bufferId: result.data.bufferId,
            chunkCount: result.data.chunkCount,
            chunkSize: result.data.chunkSize,
            totalEvents: result.data.eventCount,
            timeSteps: config.timeSteps
          });
          
          if (result.data.eventCount > 0) {
            addLog('正在读取首个事件块进行验证...', 'info');
            try {
              const chunkResult = await ipcRenderer.invoke('get-events-chunk', result.data.bufferId, 0, 100);
              if (chunkResult.success) {
                const { data, count, layout, eventSize } = chunkResult.data;
                const dataView = new DataView(data.buffer, data.byteOffset, data.byteLength);
                const firstEvent = parseSpikeEvent(dataView, 0, layout);
                addLog(`首事件验证 - 时间戳: ${firstEvent.timestamp}, 神经元ID: ${firstEvent.neuronId}`, 'info');
              }
            } catch (e) {
              addLog(`验证失败: ${e.message}`, 'error');
            }
          }
        }
      } else {
        addLog(`转换失败: ${result.error}`, 'error');
      }
    } catch (error) {
      addLog(`转换出错: ${error.message}`, 'error');
    } finally {
      setIsConverting(false);
    }
  };

  const handleConfigChange = (key, value) => {
    setConfig(prev => ({ ...prev, [key]: value }));
  };

  return (
    <div className="app">
      <header className="header">
        <h1>神经形态硬件编译器</h1>
        <p>ONNX 模型 → AER 离散时空脉冲事件流</p>
      </header>

      <div className="main-content" style={{ flexDirection: 'column', gap: '20px' }}>
        <div style={{ display: 'flex', gap: '30px' }}>
          <div className="left-panel" style={{ flex: 1 }}>
            <div className="card">
              <h2>文件选择</h2>
            <div className="file-section">
              <div className="file-input-group">
                <input
                  type="text"
                  placeholder="选择 ONNX 模型文件..."
                  value={inputPath}
                  readOnly
                />
                <button className="btn btn-primary" onClick={handleSelectOnnxFile}>
                  浏览
                </button>
              </div>
              <div className="file-input-group">
                <input
                  type="text"
                  placeholder="选择输出目录..."
                  value={outputPath}
                  readOnly
                />
                <button className="btn btn-primary" onClick={handleSelectOutputDirectory}>
                  浏览
                </button>
              </div>
            </div>
          </div>

          <div className="card">
            <h2>参数配置</h2>
            <div className="config-section">
              <div className="config-group">
                <label>神经元类型</label>
                <select
                  value={config.neuronType}
                  onChange={(e) => handleConfigChange('neuronType', e.target.value)}
                >
                  <option value="LIF">LIF (Leaky Integrate-and-Fire)</option>
                  <option value="IF">IF (Integrate-and-Fire)</option>
                  <option value="HH">Hodgkin-Huxley</option>
                </select>
              </div>

              <div className="config-row">
                <div className="config-group">
                  <label>脉冲阈值</label>
                  <input
                    type="number"
                    step="0.1"
                    value={config.threshold}
                    onChange={(e) => handleConfigChange('threshold', parseFloat(e.target.value))}
                  />
                </div>
                <div className="config-group">
                  <label>泄漏因子</label>
                  <input
                    type="number"
                    step="0.01"
                    min="0"
                    max="1"
                    value={config.leakFactor}
                    onChange={(e) => handleConfigChange('leakFactor', parseFloat(e.target.value))}
                  />
                </div>
              </div>

              <div className="config-row">
                <div className="config-group">
                  <label>时间步数</label>
                  <input
                    type="number"
                    min="1"
                    value={config.timeSteps}
                    onChange={(e) => handleConfigChange('timeSteps', parseInt(e.target.value))}
                  />
                </div>
                <div className="config-group">
                  <label>编码方式</label>
                  <select
                    value={config.encodingMethod}
                    onChange={(e) => handleConfigChange('encodingMethod', e.target.value)}
                  >
                    <option value="rate">速率编码</option>
                    <option value="temporal">时间编码</option>
                    <option value="population">群体编码</option>
                  </select>
                </div>
              </div>

              <div className="config-group">
                <label>输出格式</label>
                <select
                  value={config.outputFormat}
                  onChange={(e) => handleConfigChange('outputFormat', e.target.value)}
                >
                  <option value="aer">AER (地址事件表示)</option>
                  <option value="csv">CSV 格式</option>
                  <option value="json">JSON 格式</option>
                </select>
              </div>

              <div className="config-group">
                <label style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                  <input
                    type="checkbox"
                    checked={returnEventsToJS}
                    onChange={(e) => setReturnEventsToJS(e.target.checked)}
                    style={{ width: 'auto' }}
                  />
                  返回脉冲事件到 JS 层（内存安全模式）
                </label>
                {returnEventsToJS && (
                  <p style={{ fontSize: '12px', color: '#a0a0a0', marginTop: '5px' }}>
                    ⚡ 使用 ExternalArrayBuffer 零拷贝共享，V8 GC 自动释放
                  </p>
                )}
              </div>

              {returnEventsToJS && (
                <div className="config-group">
                  <label>分块大小 (事件数)</label>
                  <input
                    type="number"
                    min="1000"
                    step="1000"
                    value={config.chunkSize}
                    onChange={(e) => handleConfigChange('chunkSize', parseInt(e.target.value))}
                  />
                </div>
              )}
            </div>
          </div>

          {activeBufferId !== null && (
            <button
              className="btn btn-secondary"
              onClick={handleReleaseBuffer}
              style={{ width: '100%' }}
            >
              释放缓冲区 ID: {activeBufferId}
            </button>
          )}

          <button
            className="btn btn-success"
            onClick={handleConvert}
            disabled={isConverting}
          >
            {isConverting ? '转换中...' : '开始转换'}
          </button>

          {isConverting && (
            <div className="progress-bar">
              <div className="progress-fill" style={{ width: `${progress}%` }}></div>
            </div>
          )}
        </div>

        <div className="right-panel">
          <div className="card">
            <h2>模型信息</h2>
            {modelInfo ? (
              <div className="model-info">
                <div className="info-item">
                  <span className="label">模型名称</span>
                  <span className="value">{modelInfo.name || 'N/A'}</span>
                </div>
                <div className="info-item">
                  <span className="label">输入维度</span>
                  <span className="value">{modelInfo.inputShape || 'N/A'}</span>
                </div>
                <div className="info-item">
                  <span className="label">输出维度</span>
                  <span className="value">{modelInfo.outputShape || 'N/A'}</span>
                </div>
                <div className="info-item">
                  <span className="label">网络层数</span>
                  <span className="value">{modelInfo.layerCount || 0}</span>
                </div>
                <div className="info-item">
                  <span className="label">参数数量</span>
                  <span className="value">{modelInfo.paramCount || 0}</span>
                </div>
              </div>
            ) : (
              <p style={{ color: '#a0a0a0', textAlign: 'center', padding: '20px' }}>
                请选择 ONNX 模型文件以查看信息
              </p>
            )}
          </div>

          <div className="card">
            <h2>内存监控</h2>
            {memoryUsage ? (
              <div className="model-info">
                <div className="info-item">
                  <span className="label">活跃缓冲区</span>
                  <span className="value">{memoryUsage.activeBuffers}</span>
                </div>
                <div className="info-item">
                  <span className="label">总内存占用</span>
                  <span className="value">{memoryUsage.totalMB.toFixed(2)} MB</span>
                </div>
                <div className="info-item">
                  <span className="label">总字节数</span>
                  <span className="value">{memoryUsage.totalBytes.toLocaleString()}</span>
                </div>
                {activeBufferId !== null && (
                  <div className="info-item">
                    <span className="label">当前缓冲区 ID</span>
                    <span className="value">{activeBufferId}</span>
                  </div>
                )}
              </div>
            ) : (
              <p style={{ color: '#a0a0a0', textAlign: 'center', padding: '20px' }}>
                加载中...
              </p>
            )}
          </div>

          <div className="card">
            <h2>转换日志</h2>
            <div className="output-log">
              {logs.length === 0 ? (
                <div className="log-entry" style={{ color: '#a0a0a0' }}>
                  等待操作...
                </div>
              ) : (
                logs.map((log, index) => (
                  <div key={index} className={`log-entry log-${log.type}`}>
                    [{log.time}] {log.message}
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
        
        {rasterData && (
          <RasterPlot
            bufferId={rasterData.bufferId}
            chunkCount={rasterData.chunkCount}
            chunkSize={rasterData.chunkSize}
            totalEvents={rasterData.totalEvents}
            timeSteps={rasterData.timeSteps}
            onStatsUpdate={setRasterStats}
          />
        )}
        
        {!rasterData && (
          <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: '15px' }}>
            <h2>光栅图 (Raster Plot)</h2>
            <div style={{ 
              height: '400px', 
              display: 'flex', 
              alignItems: 'center', 
              justifyContent: 'center',
              background: '#0f3460',
              borderRadius: '8px',
              color: '#a0a0a0'
            }}>
              转换完成后，启用 "返回脉冲事件到 JS 层" 选项以查看光栅图
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
