const { app, BrowserWindow, ipcMain, dialog } = require('electron');
const path = require('path');
const fs = require('fs');

let mainWindow;

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1200,
    height: 800,
    webPreferences: {
      nodeIntegration: true,
      contextIsolation: false,
      enableRemoteModule: true
    }
  });

  const startUrl = process.env.ELECTRON_START_URL || 
    `file://${path.join(__dirname, 'dist/index.html')}`;
  
  mainWindow.loadURL(startUrl);
  mainWindow.webContents.openDevTools();

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

app.on('ready', createWindow);

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

app.on('activate', () => {
  if (mainWindow === null) {
    createWindow();
  }
});

ipcMain.handle('select-onnx-file', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    properties: ['openFile'],
    filters: [{ name: 'ONNX Models', extensions: ['onnx'] }]
  });
  
  if (!result.canceled && result.filePaths.length > 0) {
    return result.filePaths[0];
  }
  return null;
});

ipcMain.handle('select-output-directory', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    properties: ['openDirectory']
  });
  
  if (!result.canceled && result.filePaths.length > 0) {
    return result.filePaths[0];
  }
  return null;
});

ipcMain.handle('convert-model', async (event, params) => {
  try {
    let neuromorphicCompiler;
    try {
      neuromorphicCompiler = require('./build/Release/neuromorphic_compiler');
    } catch (e) {
      neuromorphicCompiler = require('./build/Debug/neuromorphic_compiler');
    }
    
    const result = neuromorphicCompiler.convertOnnxToAer(
      params.inputPath,
      params.outputPath,
      params.config
    );
    
    return { success: true, data: result };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

ipcMain.handle('get-model-info', async (event, filePath) => {
  try {
    let neuromorphicCompiler;
    try {
      neuromorphicCompiler = require('./build/Release/neuromorphic_compiler');
    } catch (e) {
      neuromorphicCompiler = require('./build/Debug/neuromorphic_compiler');
    }
    
    const info = neuromorphicCompiler.getModelInfo(filePath);
    return { success: true, data: info };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

ipcMain.handle('get-events-chunk', async (event, bufferId, chunkIndex, chunkSize) => {
  try {
    let neuromorphicCompiler;
    try {
      neuromorphicCompiler = require('./build/Release/neuromorphic_compiler');
    } catch (e) {
      neuromorphicCompiler = require('./build/Debug/neuromorphic_compiler');
    }
    
    const chunk = neuromorphicCompiler.getEventsChunk(bufferId, chunkIndex, chunkSize);
    return { success: true, data: chunk };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

ipcMain.handle('release-events-buffer', async (event, bufferId) => {
  try {
    let neuromorphicCompiler;
    try {
      neuromorphicCompiler = require('./build/Release/neuromorphic_compiler');
    } catch (e) {
      neuromorphicCompiler = require('./build/Debug/neuromorphic_compiler');
    }
    
    neuromorphicCompiler.releaseEventsBuffer(bufferId);
    return { success: true };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

ipcMain.handle('get-memory-usage', async () => {
  try {
    let neuromorphicCompiler;
    try {
      neuromorphicCompiler = require('./build/Release/neuromorphic_compiler');
    } catch (e) {
      neuromorphicCompiler = require('./build/Debug/neuromorphic_compiler');
    }
    
    const usage = neuromorphicCompiler.getMemoryUsage();
    return { success: true, data: usage };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

ipcMain.handle('get-events-typed-array', async (event, bufferId) => {
  try {
    let neuromorphicCompiler;
    try {
      neuromorphicCompiler = require('./build/Release/neuromorphic_compiler');
    } catch (e) {
      neuromorphicCompiler = require('./build/Debug/neuromorphic_compiler');
    }
    
    const result = neuromorphicCompiler.getEventsAsTypedArray(bufferId);
    return { success: true, data: result };
  } catch (error) {
    return { success: false, error: error.message };
  }
});
