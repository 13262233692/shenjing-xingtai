import React, { useRef, useEffect, useState, useCallback } from 'react';
const { ipcRenderer } = window.require('electron');

const RasterPlot = ({ bufferId, chunkCount, chunkSize, totalEvents, timeSteps, onStatsUpdate }) => {
  const canvasRef = useRef(null);
  const containerRef = useRef(null);
  const [isLoading, setIsLoading] = useState(false);
  const [loadedChunks, setLoadedChunks] = useState(0);
  const [viewState, setViewState] = useState({
    zoom: 1,
    offsetX: 0,
    offsetY: 0,
    maxTime: timeSteps || 100,
    maxNeuron: 1000
  });
  const [stats, setStats] = useState({
    totalSpikes: 0,
    activeNeurons: 0,
    sparsity: 0,
    avgRate: 0
  });
  
  const eventsRef = useRef([]);
  const neuronSetRef = useRef(new Set());
  const isDraggingRef = useRef(false);
  const lastMouseRef = useRef({ x: 0, y: 0 });
  const layoutRef = useRef(null);

  const parseEventsFromChunk = useCallback((chunkData) => {
    const { data, count, eventSize, layout } = chunkData;
    const events = [];
    const dataView = new DataView(data.buffer, data.byteOffset, data.byteLength);
    
    for (let i = 0; i < count; i++) {
      const offset = i * eventSize;
      const timestamp = Number(dataView.getBigUint64(offset + layout.timestampOffset, true));
      const neuronId = dataView.getUint32(offset + layout.neuronIdOffset, true);
      events.push({ t: timestamp, n: neuronId });
      neuronSetRef.current.add(neuronId);
    }
    
    return events;
  }, []);

  const loadAllChunks = useCallback(async () => {
    if (!bufferId || chunkCount <= 0) return;
    
    setIsLoading(true);
    setLoadedChunks(0);
    eventsRef.current = [];
    neuronSetRef.current.clear();
    
    let allEvents = [];
    let firstLayout = null;
    
    for (let i = 0; i < chunkCount; i++) {
      try {
        const result = await ipcRenderer.invoke('get-events-chunk', bufferId, i, chunkSize);
        if (result.success) {
          if (!firstLayout) {
            firstLayout = result.data.layout;
            layoutRef.current = result.data.layout;
          }
          const events = parseEventsFromChunk(result.data);
          allEvents = allEvents.concat(events);
          setLoadedChunks(i + 1);
        }
      } catch (e) {
        console.error('Failed to load chunk', i, e);
      }
    }
    
    eventsRef.current = allEvents;
    
    const maxT = allEvents.length > 0 ? Math.max(...allEvents.map(e => e.t)) : 100;
    const maxN = neuronSetRef.current.size > 0 ? Math.max(...Array.from(neuronSetRef.current)) + 1 : 1000;
    
    const sparsity = allEvents.length > 0 ? 
      1 - (allEvents.length / (maxT * maxN)) : 1;
    
    const newStats = {
      totalSpikes: allEvents.length,
      activeNeurons: neuronSetRef.current.size,
      sparsity: sparsity * 100,
      avgRate: allEvents.length > 0 ? (allEvents.length / maxT / maxN * 1000).toFixed(2) : 0
    };
    
    setStats(newStats);
    if (onStatsUpdate) onStatsUpdate(newStats);
    
    setViewState(prev => ({
      ...prev,
      maxTime: Math.max(maxT, 10),
      maxNeuron: Math.max(maxN, 100)
    }));
    
    setIsLoading(false);
  }, [bufferId, chunkCount, chunkSize, parseEventsFromChunk, onStatsUpdate]);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;
    const padding = { top: 40, right: 20, bottom: 40, left: 60 };
    const plotWidth = width - padding.left - padding.right;
    const plotHeight = height - padding.top - padding.bottom;
    
    ctx.fillStyle = '#0f3460';
    ctx.fillRect(0, 0, width, height);
    
    ctx.fillStyle = '#16213e';
    ctx.fillRect(padding.left, padding.top, plotWidth, plotHeight);
    
    const { zoom, offsetX, offsetY, maxTime, maxNeuron } = viewState;
    const events = eventsRef.current;
    
    const timeRange = maxTime / zoom;
    const neuronRange = Math.min(maxNeuron, 2000) / zoom;
    
    const timeStart = Math.max(0, Math.min(offsetX, maxTime - timeRange));
    const neuronStart = Math.max(0, Math.min(offsetY, maxNeuron - neuronRange));
    
    ctx.strokeStyle = '#2d3a5a';
    ctx.lineWidth = 1;
    
    const timeTicks = 10;
    for (let i = 0; i <= timeTicks; i++) {
      const x = padding.left + (i / timeTicks) * plotWidth;
      ctx.beginPath();
      ctx.moveTo(x, padding.top);
      ctx.lineTo(x, padding.top + plotHeight);
      ctx.stroke();
      
      const time = Math.round(timeStart + (i / timeTicks) * timeRange);
      ctx.fillStyle = '#a0a0a0';
      ctx.font = '11px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(`${time}`, x, padding.top + plotHeight + 20);
    }
    
    const neuronTicks = 10;
    for (let i = 0; i <= neuronTicks; i++) {
      const y = padding.top + (i / neuronTicks) * plotHeight;
      ctx.beginPath();
      ctx.moveTo(padding.left, y);
      ctx.lineTo(padding.left + plotWidth, y);
      ctx.stroke();
      
      const neuron = Math.round(neuronStart + (i / neuronTicks) * neuronRange);
      ctx.fillStyle = '#a0a0a0';
      ctx.font = '11px sans-serif';
      ctx.textAlign = 'right';
      ctx.fillText(`${neuron}`, padding.left - 10, y + 4);
    }
    
    ctx.fillStyle = '#667eea';
    ctx.font = 'bold 14px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('时间步 (Time Step)', width / 2, height - 10);
    
    ctx.save();
    ctx.translate(15, height / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('神经元 ID', 0, 0);
    ctx.restore();
    
    if (events.length === 0) {
      ctx.fillStyle = '#a0a0a0';
      ctx.font = '14px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('加载中...', padding.left + plotWidth / 2, padding.top + plotHeight / 2);
      return;
    }
    
    const pointSize = Math.max(1, Math.min(3, 800 / Math.sqrt(events.length / zoom)));
    
    ctx.fillStyle = '#38ef7d';
    ctx.globalAlpha = 0.6;
    
    let drawn = 0;
    const stride = Math.max(1, Math.floor(events.length / 50000));
    
    for (let i = 0; i < events.length; i += stride) {
      const event = events[i];
      
      if (event.t < timeStart || event.t >= timeStart + timeRange) continue;
      if (event.n < neuronStart || event.n >= neuronStart + neuronRange) continue;
      
      const x = padding.left + ((event.t - timeStart) / timeRange) * plotWidth;
      const y = padding.top + ((event.n - neuronStart) / neuronRange) * plotHeight;
      
      ctx.beginPath();
      ctx.arc(x, y, pointSize, 0, Math.PI * 2);
      ctx.fill();
      drawn++;
    }
    
    ctx.globalAlpha = 1;
    
    ctx.fillStyle = '#eaeaea';
    ctx.font = '12px sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(`显示: ${drawn} 个脉冲 / ${events.length} 总脉冲`, padding.left, padding.top - 15);
    ctx.fillText(`缩放: ${zoom.toFixed(1)}x`, padding.left + 250, padding.top - 15);
    
    ctx.fillStyle = '#38ef7d';
    ctx.fillRect(width - padding.right - 100, padding.top - 12, 10, 10);
    ctx.fillStyle = '#eaeaea';
    ctx.fillText('脉冲事件', width - padding.right - 85, padding.top - 3);
    
  }, [viewState]);

  const handleWheel = useCallback((e) => {
    e.preventDefault();
    const delta = e.deltaY > 0 ? 0.8 : 1.25;
    setViewState(prev => ({
      ...prev,
      zoom: Math.max(1, Math.min(100, prev.zoom * delta))
    }));
  }, []);

  const handleMouseDown = useCallback((e) => {
    isDraggingRef.current = true;
    lastMouseRef.current = { x: e.clientX, y: e.clientY };
  }, []);

  const handleMouseMove = useCallback((e) => {
    if (!isDraggingRef.current) return;
    
    const dx = e.clientX - lastMouseRef.current.x;
    const dy = e.clientY - lastMouseRef.current.y;
    lastMouseRef.current = { x: e.clientX, y: e.clientY };
    
    const canvas = canvasRef.current;
    const padding = { left: 60, right: 20, top: 40, bottom: 40 };
    const plotWidth = canvas.width - padding.left - padding.right;
    const plotHeight = canvas.height - padding.top - padding.bottom;
    
    const { zoom, maxTime, maxNeuron } = viewState;
    const timeRange = maxTime / zoom;
    const neuronRange = Math.min(maxNeuron, 2000) / zoom;
    
    const timeDelta = -(dx / plotWidth) * timeRange;
    const neuronDelta = -(dy / plotHeight) * neuronRange;
    
    setViewState(prev => ({
      ...prev,
      offsetX: Math.max(0, Math.min(maxTime - timeRange, prev.offsetX + timeDelta)),
      offsetY: Math.max(0, Math.min(maxNeuron - neuronRange, prev.offsetY + neuronDelta))
    }));
  }, [viewState]);

  const handleMouseUp = useCallback(() => {
    isDraggingRef.current = false;
  }, []);

  const handleResetView = useCallback(() => {
    setViewState(prev => ({
      ...prev,
      zoom: 1,
      offsetX: 0,
      offsetY: 0
    }));
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;
    
    const resizeCanvas = () => {
      const rect = container.getBoundingClientRect();
      canvas.width = rect.width;
      canvas.height = 400;
      draw();
    };
    
    resizeCanvas();
    window.addEventListener('resize', resizeCanvas);
    
    return () => window.removeEventListener('resize', resizeCanvas);
  }, [draw]);

  useEffect(() => {
    draw();
  }, [draw]);

  useEffect(() => {
    if (bufferId) {
      loadAllChunks();
    }
    
    return () => {
      eventsRef.current = [];
      neuronSetRef.current.clear();
    };
  }, [bufferId, loadAllChunks]);

  return (
    <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: '15px' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <h2 style={{ margin: 0 }}>光栅图 (Raster Plot)</h2>
        <div style={{ display: 'flex', gap: '10px' }}>
          <button className="btn btn-secondary" onClick={handleResetView} style={{ padding: '6px 12px', fontSize: '12px' }}>
            重置视图
          </button>
          {bufferId && (
            <button 
              className="btn btn-primary" 
              onClick={loadAllChunks} 
              disabled={isLoading}
              style={{ padding: '6px 12px', fontSize: '12px' }}
            >
              {isLoading ? `加载中 ${loadedChunks}/${chunkCount}` : '重新加载'}
            </button>
          )}
        </div>
      </div>
      
      {bufferId ? (
        <>
          <div 
            ref={containerRef}
            style={{ 
              width: '100%', 
              cursor: isDraggingRef.current ? 'grabbing' : 'grab',
              userSelect: 'none'
            }}
            onWheel={handleWheel}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={handleMouseUp}
          >
            <canvas ref={canvasRef} />
          </div>
          
          <div style={{ 
            display: 'grid', 
            gridTemplateColumns: 'repeat(4, 1fr)', 
            gap: '10px',
            marginTop: '10px' 
          }}>
            <div style={{ 
              background: '#0f3460', 
              padding: '12px', 
              borderRadius: '8px',
              textAlign: 'center'
            }}>
              <div style={{ fontSize: '12px', color: '#a0a0a0' }}>总脉冲数</div>
              <div style={{ fontSize: '20px', fontWeight: 'bold', color: '#667eea' }}>
                {stats.totalSpikes.toLocaleString()}
              </div>
            </div>
            <div style={{ 
              background: '#0f3460', 
              padding: '12px', 
              borderRadius: '8px',
              textAlign: 'center'
            }}>
              <div style={{ fontSize: '12px', color: '#a0a0a0' }}>活跃神经元</div>
              <div style={{ fontSize: '20px', fontWeight: 'bold', color: '#38ef7d' }}>
                {stats.activeNeurons.toLocaleString()}
              </div>
            </div>
            <div style={{ 
              background: '#0f3460', 
              padding: '12px', 
              borderRadius: '8px',
              textAlign: 'center'
            }}>
              <div style={{ fontSize: '12px', color: '#a0a0a0' }}>稀疏度</div>
              <div style={{ fontSize: '20px', fontWeight: 'bold', color: '#feca57' }}>
                {stats.sparsity.toFixed(2)}%
              </div>
            </div>
            <div style={{ 
              background: '#0f3460', 
              padding: '12px', 
              borderRadius: '8px',
              textAlign: 'center'
            }}>
              <div style={{ fontSize: '12px', color: '#a0a0a0' }}>平均发放率</div>
              <div style={{ fontSize: '20px', fontWeight: 'bold', color: '#ff6b6b' }}>
                {stats.avgRate} Hz
              </div>
            </div>
          </div>
          
          <div style={{ fontSize: '12px', color: '#a0a0a0', textAlign: 'center' }}>
            💡 提示：滚轮缩放，拖拽平移，观察脉冲发放的时空模式
          </div>
        </>
      ) : (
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
      )}
    </div>
  );
};

export default RasterPlot;
