'use client';

import { useState, useCallback, useRef, useEffect } from 'react';

interface Prediction {
  className: string;
  confidence: number;
  rank: number;
}

interface ClassifyResult {
  predictions: Prediction[];
  processingTime: number;
  preprocessedImage?: string;
  model?: string;
}

type ModelType = 'cnn' | 'vit';

const MODEL_OPTIONS = {
  cnn: { label: 'CNN', description: 'EfficientNet-B3' },
  vit: { label: 'ViT', description: 'Vision Transformer' },
};

interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface RandomBirdInfo {
  displayName: string;
  audubonUrl: string;
  credit: string;
}

export default function Home() {
  const [selectedImage, setSelectedImage] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isClassifying, setIsClassifying] = useState(false);
  const [result, setResult] = useState<ClassifyResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Random bird state
  const [isLoadingRandomBird, setIsLoadingRandomBird] = useState(false);
  const [randomBirdInfo, setRandomBirdInfo] = useState<RandomBirdInfo | null>(null);

  // LLM bird info state
  const [birdInfo, setBirdInfo] = useState<string | null>(null);
  const [isLoadingBirdInfo, setIsLoadingBirdInfo] = useState(false);

  // Model selection state
  const [selectedModel, setSelectedModel] = useState<ModelType>('cnn');

  // Bounding box drawing state
  const [boundingBox, setBoundingBox] = useState<BoundingBox | null>(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [drawStart, setDrawStart] = useState<{ x: number; y: number } | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  // Image natural dimensions for coordinate conversion
  const [imageDimensions, setImageDimensions] = useState<{ width: number; height: number } | null>(null);

  const handleFile = useCallback((file: File) => {
    if (!file.type.startsWith('image/')) {
      setError('Please upload an image file');
      return;
    }

    setSelectedFile(file);
    setResult(null);
    setError(null);
    setBoundingBox(null);

    const reader = new FileReader();
    reader.onload = (e) => {
      setSelectedImage(e.target?.result as string);
    };
    reader.readAsDataURL(file);
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);

    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  }, [handleFile]);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  const handleFileSelect = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
  }, [handleFile]);

  // Set up canvas when image loads
  useEffect(() => {
    if (selectedImage && imageRef.current && canvasRef.current && containerRef.current) {
      const img = imageRef.current;
      const canvas = canvasRef.current;

      const setupCanvas = () => {
        // Store natural dimensions for coordinate conversion
        setImageDimensions({ width: img.naturalWidth, height: img.naturalHeight });

        // Match canvas size to displayed image size
        const rect = img.getBoundingClientRect();
        canvas.width = rect.width;
        canvas.height = rect.height;
        canvas.style.width = `${rect.width}px`;
        canvas.style.height = `${rect.height}px`;
      };

      if (img.complete) {
        setupCanvas();
      } else {
        img.onload = setupCanvas;
      }

      // Handle resize
      const resizeObserver = new ResizeObserver(setupCanvas);
      resizeObserver.observe(img);

      return () => resizeObserver.disconnect();
    }
  }, [selectedImage]);

  // Draw bounding box on canvas
  useEffect(() => {
    if (!canvasRef.current) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (boundingBox) {
      // Draw semi-transparent overlay outside the box
      ctx.fillStyle = 'rgba(0, 0, 0, 0.5)';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // Clear the bounding box area
      ctx.clearRect(boundingBox.x, boundingBox.y, boundingBox.width, boundingBox.height);

      // Draw bounding box border
      ctx.strokeStyle = '#4a5d4a';
      ctx.lineWidth = 3;
      ctx.strokeRect(boundingBox.x, boundingBox.y, boundingBox.width, boundingBox.height);

      // Draw corner handles
      const handleSize = 10;
      ctx.fillStyle = '#4a5d4a';
      const corners = [
        { x: boundingBox.x, y: boundingBox.y },
        { x: boundingBox.x + boundingBox.width, y: boundingBox.y },
        { x: boundingBox.x, y: boundingBox.y + boundingBox.height },
        { x: boundingBox.x + boundingBox.width, y: boundingBox.y + boundingBox.height },
      ];
      corners.forEach(corner => {
        ctx.fillRect(corner.x - handleSize / 2, corner.y - handleSize / 2, handleSize, handleSize);
      });
    }
  }, [boundingBox]);

  const getCanvasCoordinates = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };

    const rect = canvas.getBoundingClientRect();
    return {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
    };
  };

  const handleCanvasMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const coords = getCanvasCoordinates(e);
    setIsDrawing(true);
    setDrawStart(coords);
    setBoundingBox(null);
    // Clear previous result when starting to draw a new box
    setResult(null);
  };

  const handleCanvasMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!isDrawing || !drawStart) return;

    const coords = getCanvasCoordinates(e);
    const x = Math.min(drawStart.x, coords.x);
    const y = Math.min(drawStart.y, coords.y);
    const width = Math.abs(coords.x - drawStart.x);
    const height = Math.abs(coords.y - drawStart.y);

    setBoundingBox({ x, y, width, height });
  };

  const handleCanvasMouseUp = () => {
    setIsDrawing(false);
    setDrawStart(null);
  };

  const clearBoundingBox = () => {
    setBoundingBox(null);
  };

  // Convert displayed coordinates to image coordinates
  const getImageBoundingBox = (): BoundingBox | null => {
    if (!boundingBox || !canvasRef.current || !imageDimensions) return null;

    const canvas = canvasRef.current;
    const scaleX = imageDimensions.width / canvas.width;
    const scaleY = imageDimensions.height / canvas.height;

    return {
      x: Math.round(boundingBox.x * scaleX),
      y: Math.round(boundingBox.y * scaleY),
      width: Math.round(boundingBox.width * scaleX),
      height: Math.round(boundingBox.height * scaleY),
    };
  };

  const fetchBirdInfo = async (birdName: string) => {
    setIsLoadingBirdInfo(true);
    try {
      const response = await fetch('/api/bird-info', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ birdName }),
      });

      if (response.ok) {
        const data = await response.json();
        setBirdInfo(data.info);
      }
    } catch (err) {
      console.error('Failed to fetch bird info:', err);
    } finally {
      setIsLoadingBirdInfo(false);
    }
  };

  const classifyImage = async () => {
    if (!selectedFile) return;

    setIsClassifying(true);
    setError(null);
    setBirdInfo(null);

    try {
      const formData = new FormData();
      formData.append('image', selectedFile);
      formData.append('model', selectedModel);

      // Add bounding box if drawn (in image coordinates)
      const imageBbox = getImageBoundingBox();
      if (imageBbox) {
        formData.append('boundingBox', JSON.stringify(imageBbox));
      }

      const response = await fetch('/api/classify', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const data = await response.json();
        throw new Error(data.error || 'Classification failed');
      }

      const data: ClassifyResult = await response.json();
      setResult(data);

      // Fetch bird info from LLM for top prediction
      const topBirdName = formatClassName(data.predictions[0].className);
      fetchBirdInfo(topBirdName);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred');
    } finally {
      setIsClassifying(false);
    }
  };

  const resetState = () => {
    setSelectedImage(null);
    setSelectedFile(null);
    setResult(null);
    setError(null);
    setBoundingBox(null);
    setImageDimensions(null);
    setRandomBirdInfo(null);
    setBirdInfo(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const loadRandomBird = async () => {
    setIsLoadingRandomBird(true);
    setError(null);
    setResult(null);
    setBoundingBox(null);
    setRandomBirdInfo(null);

    try {
      const response = await fetch('/api/random-bird');
      const data = await response.json();

      if (!data.success) {
        throw new Error(data.error || 'Failed to load random bird');
      }

      // Fetch the image and convert to a File object
      const imageResponse = await fetch(data.imageUrl);
      if (!imageResponse.ok) {
        throw new Error('Failed to fetch bird image');
      }

      const imageBlob = await imageResponse.blob();
      const file = new File([imageBlob], `${data.className}.jpg`, { type: 'image/jpeg' });

      setSelectedFile(file);
      setSelectedImage(data.imageUrl);
      setRandomBirdInfo({
        displayName: data.displayName,
        audubonUrl: data.audubonUrl,
        credit: data.credit,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load random bird');
    } finally {
      setIsLoadingRandomBird(false);
    }
  };

  const formatClassName = (name: string) => {
    // Convert "0799_American_Goldfinch" to "American Goldfinch"
    return name.replace(/^\d+_/, '').replace(/_/g, ' ');
  };

  return (
    <div className="min-h-screen bg-[#f8f6f1] relative overflow-hidden">
      {/* Subtle texture overlay */}
      <div className="fixed inset-0 opacity-[0.015] pointer-events-none bg-[url('data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzMDAiIGhlaWdodD0iMzAwIj48ZmlsdGVyIGlkPSJhIiB4PSIwIiB5PSIwIj48ZmVUdXJidWxlbmNlIGJhc2VGcmVxdWVuY3k9Ii43NSIgc3RpdGNoVGlsZXM9InN0aXRjaCIgdHlwZT0iZnJhY3RhbE5vaXNlIi8+PGZlQ29sb3JNYXRyaXggdHlwZT0ic2F0dXJhdGUiIHZhbHVlcz0iMCIvPjwvZmlsdGVyPjxyZWN0IHdpZHRoPSIxMDAlIiBoZWlnaHQ9IjEwMCUiIGZpbHRlcj0idXJsKCNhKSIvPjwvc3ZnPg==')]" />

      {/* Decorative elements */}
      <div className="fixed top-0 right-0 w-96 h-96 bg-gradient-to-bl from-[#c4d4c0]/20 to-transparent rounded-full blur-3xl" />
      <div className="fixed bottom-0 left-0 w-80 h-80 bg-gradient-to-tr from-[#d4c4a8]/20 to-transparent rounded-full blur-3xl" />

      <div className="relative z-10 max-w-4xl mx-auto px-6 py-16">
        {/* Header */}
        <header className="text-center mb-16 animate-fadeIn">
          <div className="inline-flex items-center gap-2 px-4 py-2 bg-[#4a5d4a]/10 rounded-full text-[#4a5d4a] text-sm tracking-wide mb-6">
            <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z" />
            </svg>
            <span>AI-Powered Identification</span>
          </div>

          <h1 className="font-serif text-5xl md:text-6xl text-[#2d3a2d] mb-4 tracking-tight">
            NABirds
            <span className="block text-3xl md:text-4xl text-[#5a6b5a] mt-2 font-light italic">
              Field Guide
            </span>
          </h1>

          <p className="text-[#6b7c6b] text-lg max-w-xl mx-auto leading-relaxed">
            Upload a photograph of any North American bird and our neural network
            will identify the species from over <span className="text-[#4a5d4a] font-medium">555 categories</span>.
          </p>
        </header>

        {/* Main content */}
        <main className="space-y-8">
          {/* Upload area */}
          <div
            className={`
              relative bg-white/70 backdrop-blur-sm rounded-2xl border-2 border-dashed
              transition-all duration-300 ease-out overflow-hidden
              ${isDragging
                ? 'border-[#4a5d4a] bg-[#4a5d4a]/5 scale-[1.02]'
                : 'border-[#c4cec4] hover:border-[#8a9a8a]'}
              ${selectedImage ? 'p-0' : 'p-12'}
            `}
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
          >
            {selectedImage ? (
              <div className="relative" ref={containerRef}>
                <img
                  ref={imageRef}
                  src={selectedImage}
                  alt="Selected bird"
                  className="w-full h-auto max-h-[500px] object-contain"
                />
                {/* Canvas overlay for bounding box drawing */}
                <canvas
                  ref={canvasRef}
                  className="absolute top-0 left-0 cursor-crosshair"
                  onMouseDown={handleCanvasMouseDown}
                  onMouseMove={handleCanvasMouseMove}
                  onMouseUp={handleCanvasMouseUp}
                  onMouseLeave={handleCanvasMouseUp}
                />
                <button
                  onClick={resetState}
                  className="absolute top-4 right-4 p-2 bg-white/90 hover:bg-white rounded-full shadow-lg transition-all hover:scale-110 z-10"
                  title="Remove image"
                >
                  <svg className="w-5 h-5 text-[#5a6b5a]" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                  </svg>
                </button>
                {/* Random bird info banner - compact horizontal */}
                {randomBirdInfo && (
                  <div className="absolute top-2 left-2 right-12 z-10">
                    <div className="bg-[#d4c4a8]/90 backdrop-blur-sm rounded px-3 py-1.5 shadow-md inline-flex items-center gap-3 text-xs">
                      <span className="text-[#4a5d4a] font-medium whitespace-nowrap">Can you ID this bird?</span>
                      <span className="text-[#6b5d4a] bg-white/50 px-2 py-0.5 rounded whitespace-nowrap">Answer: {randomBirdInfo.displayName}</span>
                      <a
                        href={randomBirdInfo.audubonUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-[#6b5d4a] underline hover:text-[#4a5d4a] whitespace-nowrap"
                      >
                        Audubon
                      </a>
                    </div>
                  </div>
                )}
                {/* Bounding box instructions/status - compact horizontal */}
                <div className="absolute bottom-2 left-2 z-10">
                  <div className="bg-white/90 backdrop-blur-sm rounded px-3 py-1.5 shadow-md inline-flex items-center gap-2 text-xs">
                    <svg className="w-3.5 h-3.5 text-[#4a5d4a]" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 8V4m0 0h4M4 4l5 5m11-1V4m0 0h-4m4 0l-5 5M4 16v4m0 0h4m-4 0l5-5m11 5l-5-5m5 5v-4m0 4h-4" />
                    </svg>
                    {boundingBox ? (
                      <>
                        <span className="text-[#4a5d4a] font-medium">Box drawn</span>
                        <button
                          onClick={clearBoundingBox}
                          className="text-[#8a9a8a] hover:text-[#5a6b5a] underline"
                        >
                          Clear
                        </button>
                      </>
                    ) : (
                      <span className="text-[#6b7c6b]">Draw box around bird (optional)</span>
                    )}
                  </div>
                </div>
              </div>
            ) : (
              <div className="text-center">
                <div className="w-20 h-20 mx-auto mb-6 rounded-full bg-gradient-to-br from-[#c4d4c0] to-[#a4b4a0] flex items-center justify-center">
                  <svg className="w-10 h-10 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
                  </svg>
                </div>

                <p className="text-[#4a5d4a] text-xl font-medium mb-2">
                  Drop your bird photo here
                </p>
                <p className="text-[#8a9a8a] mb-6">
                  or click to browse your files
                </p>

                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  onChange={handleFileSelect}
                  className="hidden"
                  id="file-upload"
                />
                <div className="flex flex-row items-center justify-center gap-3">
                  <label
                    htmlFor="file-upload"
                    className="inline-flex items-center gap-2 px-5 py-2.5 bg-[#4a5d4a] text-white rounded-full cursor-pointer hover:bg-[#3d4d3d] transition-colors text-sm"
                  >
                    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
                    </svg>
                    Select Image
                  </label>
                  <span className="text-[#8a9a8a] text-sm">or</span>
                  <button
                    onClick={loadRandomBird}
                    disabled={isLoadingRandomBird}
                    className={`
                      inline-flex items-center gap-2 px-5 py-2.5 rounded-full transition-all text-sm
                      ${isLoadingRandomBird
                        ? 'bg-[#c4cec4] cursor-not-allowed text-[#6b7c6b]'
                        : 'bg-[#d4c4a8] text-[#4a5d4a] hover:bg-[#c4b498] cursor-pointer'}
                    `}
                  >
                    {isLoadingRandomBird ? (
                      <>
                        <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24">
                          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                          <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                        </svg>
                        Loading...
                      </>
                    ) : (
                      <>
                        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
                        </svg>
                        Random Bird
                      </>
                    )}
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Model selector and Classify button */}
          {selectedImage && !result && (
            <div className="text-center animate-slideUp space-y-4">
              {/* Model selector */}
              <div className="inline-flex items-center gap-2 bg-white/70 backdrop-blur-sm rounded-full p-1 border border-[#c4cec4]">
                {(Object.keys(MODEL_OPTIONS) as ModelType[]).map((modelKey) => (
                  <button
                    key={modelKey}
                    onClick={() => setSelectedModel(modelKey)}
                    className={`
                      px-4 py-2 rounded-full text-sm font-medium transition-all
                      ${selectedModel === modelKey
                        ? 'bg-[#4a5d4a] text-white shadow-md'
                        : 'text-[#6b7c6b] hover:text-[#4a5d4a] hover:bg-white/50'}
                    `}
                  >
                    <span className="font-semibold">{MODEL_OPTIONS[modelKey].label}</span>
                    <span className="hidden sm:inline text-xs opacity-75 ml-1">
                      ({MODEL_OPTIONS[modelKey].description})
                    </span>
                  </button>
                ))}
              </div>

              <div>
                <button
                  onClick={classifyImage}
                  disabled={isClassifying}
                  className={`
                    inline-flex items-center gap-3 px-8 py-4 rounded-full text-lg font-medium
                    transition-all duration-300 transform
                    ${isClassifying
                      ? 'bg-[#8a9a8a] cursor-not-allowed'
                      : 'bg-[#4a5d4a] hover:bg-[#3d4d3d] hover:scale-105 hover:shadow-xl'}
                    text-white shadow-lg
                  `}
                >
                  {isClassifying ? (
                    <>
                      <svg className="w-5 h-5 animate-spin" fill="none" viewBox="0 0 24 24">
                        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                      </svg>
                      Analyzing...
                    </>
                  ) : (
                    <>
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                      </svg>
                      Identify Species
                      {boundingBox && (
                        <span className="text-sm opacity-75">(cropped)</span>
                      )}
                    </>
                  )}
                </button>
              </div>
            </div>
          )}

          {/* Error display */}
          {error && (
            <div className="bg-red-50 border border-red-200 rounded-xl p-4 text-red-700 text-center animate-shake">
              <p className="font-medium">{error}</p>
            </div>
          )}

          {/* Results */}
          {result && (
            <div className="animate-slideUp">
              <div className="bg-white/80 backdrop-blur-sm rounded-2xl shadow-xl overflow-hidden border border-[#e4ece4]">
                {/* Preprocessed image preview - commented out but kept for debugging
                {result.preprocessedImage && (
                  <div className="p-4 bg-[#f0f4f0] border-b border-[#e4ece4] flex items-center gap-4">
                    <div className="flex-shrink-0">
                      <img
                        src={result.preprocessedImage}
                        alt="Preprocessed input (224x224)"
                        className="w-28 h-28 rounded-lg border-2 border-[#c4cec4] shadow-sm"
                        style={{ imageRendering: 'pixelated' }}
                      />
                    </div>
                    <div className="text-sm text-[#6b7c6b]">
                      <p className="font-medium text-[#4a5d4a] mb-1">Model Input</p>
                      <p>224 x 224 pixels</p>
                      <p className="text-xs mt-1 opacity-75">
                        {boundingBox ? 'Cropped from selection' : 'Resized from original'}
                      </p>
                    </div>
                  </div>
                )}
                */}
                {/* Top prediction */}
                <div className="p-8 bg-gradient-to-r from-[#4a5d4a] to-[#5a6d5a] text-white">
                  <div className="flex items-start justify-between">
                    <div>
                      <p className="text-[#c4d4c4] text-sm uppercase tracking-wider mb-1">
                        Species Identified
                      </p>
                      <h2 className="font-serif text-3xl md:text-4xl italic">
                        {formatClassName(result.predictions[0].className)}
                      </h2>
                    </div>
                    <div className="text-right">
                      <p className="text-[#c4d4c4] text-sm uppercase tracking-wider mb-1">
                        Confidence
                      </p>
                      <p className="text-4xl font-light">
                        {(result.predictions[0].confidence * 100).toFixed(1)}%
                      </p>
                    </div>
                  </div>
                  {/* LLM Bird Info */}
                  {(isLoadingBirdInfo || birdInfo) && (
                    <div className="mt-4 pt-4 border-t border-white/20">
                      {isLoadingBirdInfo ? (
                        <div className="flex items-center gap-2 text-[#c4d4c4] text-sm">
                          <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24">
                            <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                            <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                          </svg>
                          Loading bird facts...
                        </div>
                      ) : (
                        <p className="text-[#e4f4e4] text-sm leading-relaxed">
                          {birdInfo}
                        </p>
                      )}
                    </div>
                  )}
                </div>

                {/* Other predictions */}
                <div className="p-6">
                  <p className="text-[#6b7c6b] text-sm uppercase tracking-wider mb-4">
                    Other Possibilities
                  </p>
                  <div className="space-y-3">
                    {result.predictions.slice(1).map((pred, idx) => (
                      <div
                        key={idx}
                        className="flex items-center justify-between p-3 bg-[#f8f6f1] rounded-lg"
                        style={{ animationDelay: `${idx * 100}ms` }}
                      >
                        <span className="text-[#4a5d4a] font-medium">
                          {formatClassName(pred.className)}
                        </span>
                        <div className="flex items-center gap-3">
                          <div className="w-24 h-2 bg-[#e4ece4] rounded-full overflow-hidden">
                            <div
                              className="h-full bg-[#8a9a8a] rounded-full transition-all duration-500"
                              style={{ width: `${pred.confidence * 100}%` }}
                            />
                          </div>
                          <span className="text-[#6b7c6b] text-sm w-14 text-right">
                            {(pred.confidence * 100).toFixed(1)}%
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Footer */}
                <div className="px-6 py-4 bg-[#f8f6f1] border-t border-[#e4ece4] flex items-center justify-between">
                  <div className="text-[#8a9a8a] text-sm">
                    <span>{result.processingTime}ms</span>
                    {result.model && (
                      <span className="ml-2 px-2 py-0.5 bg-[#e4ece4] rounded text-xs">
                        {result.model}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-4">
                    <button
                      onClick={() => setResult(null)}
                      className="text-[#6b7c6b] hover:text-[#4a5d4a] font-medium text-sm flex items-center gap-1"
                    >
                      <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 8V4m0 0h4M4 4l5 5m11-1V4m0 0h-4m4 0l-5 5M4 16v4m0 0h4m-4 0l5-5m11 5l-5-5m5 5v-4m0 4h-4" />
                      </svg>
                      Draw Box & Retry
                    </button>
                    <button
                      onClick={resetState}
                      className="text-[#4a5d4a] hover:text-[#3d4d3d] font-medium text-sm flex items-center gap-1"
                    >
                      <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
                      </svg>
                      New Image
                    </button>
                  </div>
                </div>
              </div>
            </div>
          )}
        </main>

        {/* Footer */}
        <footer className="mt-16 text-center text-[#8a9a8a] text-sm">
          <p>
            Trained on the{' '}
            <a
              href="https://dl.allaboutbirds.org/nabirds"
              target="_blank"
              rel="noopener noreferrer"
              className="text-[#4a5d4a] hover:underline"
            >
              NABirds Dataset
            </a>
            {' '}from Cornell Lab of Ornithology
          </p>
          <p className="mt-1">
            555 species &bull; ~48,000 training images &bull; CNN &amp; ViT models
          </p>
        </footer>
      </div>
    </div>
  );
}
